# CoTAG: Post-Training Visual Autoregressive Models in Native Code Space

CoTAG is a decoder-free post-training pipeline for autoregressive image
generation. A visual autoregressive policy emits discrete BSQ code sequences,
and CoTAG defines every training signal directly on those codes, so neither
the pixel renderer nor an image-space reward model is called during RL.

It has three parts:

1. **Code RM distillation.** An SFT policy is rolled out, the rollouts are
   rendered once and scored by an image-space teacher (HPSv2, GenEval or OCR),
   and a small transformer reward model is trained on `(prompt, BSQ codes)` with
   a ListNet ranking loss to reproduce the teacher's within-prompt ranking.
2. **Code-Space GRPO.** GRPO on the policy where the reward is the Code RM's
   score of the sampled codes. One specialist is trained per teacher reward.
3. **Code-Space MOPD.** The specialists are fused into a single student. The
   student samples its own rollouts, each rollout is scored by the specialist
   routed from the prompt's domain tag, and the clipped per-token
   `log p_teacher - log p_student` is used as a dense advantage.

```
SFT policy ──rollout──> BSQ codes ──decoder──> image ──teacher──> reward
                          │                                       │
                          └──────────────> Code RM (ListNet) <────┘
                                                │
            ┌───────────────────────────────────┴──────────────────────┐
            │                   Code-Space GRPO (per teacher)           │
            │   policy ──rollout──> BSQ codes ──Code RM──> advantage    │
            │                    HPSv2 / OCR / GenEval specialists      │
            └───────────────────────────┬──────────────────────────────┘
                                        │  Code-Space MOPD
                    student ──rollout──> BSQ codes ──routed specialist log-prob──> update
```

The code is built on [UniAR](https://github.com/ShareLab-SII/UniAR) (policy,
BSQ tokenizer and SD3 renderer) and on a vendored fork of
[TRL](https://github.com/huggingface/trl) (`UniARGRPOTrainer`).

## Repository layout

```
uniar/                         UniAR policy, BSQ tokenizer and decoder (unmodified upstream)
inference/                     prompt construction and batched sampling
train/rl/
  stage3_grpo.py               single training entry: render | renderfree | mixed | opd
  dataset.py                   prompt dataset (.jsonl or dataset-mix .yaml)
  reward_funcs.py              image-space teacher rewards and the Code RM reward
  opd_reward_func.py           Code-Space MOPD teacher routing and log-probs
  mixed_reward_func.py         per-task routing to several Code RMs (baseline)
  token_reward/                Code RM model, data, ListNet trainer and scorer
  reward_server/               decoder, HPSv2, GenEval, OCR and UnifiedReward servers
  trl/                         vendored TRL fork (Apache-2.0)
configs/                       DeepSpeed config, MOPD teacher and mixed-route templates
data/rl_demo/                  60 demo prompts (general / ocr / geneval)
scripts/                       launch scripts for every step
eval/                          benchmark prompts, sampling and HPSv2 Benchmark scoring
```

## Installation

```bash
conda create -n cotag python=3.10 -y && conda activate cotag
pip install torch==2.7.0  # match the CUDA build of your driver
pip install -r requirements.txt                 # code-space training
pip install -r requirements-render.txt          # only for teacher data collection and sampling
```

`mmdetection` and `mmcv` are needed only by the GenEval reward server; see the
comment in `requirements-render.txt`.

All examples below use these placeholders:

| Placeholder | Content |
|---|---|
| `/PATH/TO/UniAR-SFT` | [`ShareLab-SII/UniAR-SFT`](https://huggingface.co/ShareLab-SII/UniAR-SFT), which contains `ar_model/`, `bsq_encoder/`, `sd3_transformer/` and `sd3_pipeline/` |
| `/PATH/TO/prompts.jsonl` | training prompts (see [Training prompts](#training-prompts)) |
| `outputs/` | any writable directory for data, Code RMs and runs |

Scripts are run from the repository root and take their settings from
environment variables. Paths are resolved relative to the repository root
unless they are absolute.

## Pretrained weights

The three Code RMs and the three specialists from the paper are released at
[`Tangc03/CoTAG`](https://huggingface.co/Tangc03/CoTAG) under Apache-2.0:

```
Tangc03/CoTAG
  code_rm/{hpsv2,ocr,geneval}          config.json, model.pt, metrics.json
  specialists/{hpsv2,ocr,geneval}      UniAR policy checkpoints
```

Download it with `hf download Tangc03/CoTAG --repo-type model --local-dir /PATH/TO/CoTAG-weights`
and pass the sub-directories to the scripts, for example
`TOKEN_REWARD_MODEL_PATH=/PATH/TO/CoTAG-weights/code_rm/hpsv2` or, in
`configs/mopd_teachers.json`,
`"full_checkpoint": "/PATH/TO/CoTAG-weights/specialists/ocr"`.
The specialists contain the policy only; rendering uses the decoder from
`/PATH/TO/UniAR-SFT`.

## Training prompts

Prompts are a `.jsonl` file with one record per prompt:

```json
{"instruction": "a quote \"Hello World\" written in red", "number": 0, "task": "ocr", "metadata": {}}
```

`task` selects the reward: `general` prompts are scored by the default reward,
`ocr` and `geneval` prompts by their own rewards. `metadata` carries the
GenEval fields (`tag`, `include`, `prompt`) for GenEval scoring. A `.yaml`
file mixes several `.jsonl` files (see `data/rl_demo/demo_mix.yaml`).

`data/rl_demo/` holds 20 prompts per domain and is enough for a smoke test.
The paper uses about 42.6k domain-tagged prompts from
[BLIP3o-60k](https://huggingface.co/datasets/BLIP3o/BLIP3o-60k): 30,000 general
prompts, the 9,999 OCR prompts of its `text_1` and `text_2` subsets (tagged
`ocr`, with the quoted string as `raw_prompt`), and 2,594 prompts from its
`geneval_train` subset (tagged `geneval`).

## Step 0: start the image-space servers

Teacher data collection is the only step that renders images. Start the decoder
and the teacher reward server you need, each on its own GPU:

```bash
# decoder: one server per listed GPU, ports 18000, 18001, ...
UNIAR_PATH=/PATH/TO/UniAR-SFT bash scripts/run_reward_server.sh decode 0

# HPSv2 (also GenEval and OCR, see the script header for their variables)
HPSV2_CKPT=/PATH/TO/HPS_v2.1_compressed.pt \
CLIP_PATH=/PATH/TO/open_clip_pytorch_model.bin \
bash scripts/run_reward_server.sh hpsv2 1

export HPSV2_API_ADDRESS=http://127.0.0.1:18011
```

| Server | Weights | Address variable |
|---|---|---|
| `hpsv2` | `HPS_v2.1_compressed.pt` from [HPSv2](https://github.com/tgxs002/HPSv2), CLIP ViT-H/14 from [`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) | `HPSV2_API_ADDRESS` (port 18011) |
| `geneval` | Mask2Former Swin-S from the mmdetection model zoo, open_clip ViT-L/14 | `GENEVAL_API_ADDRESS` (port 18012) |
| `ocr` | EasyOCR English models | `OCR_API_ADDRESS` (port 18013) |
| `unified_reward` | [`CodeGoat24/UnifiedReward-2.0-qwen3vl-32b`](https://huggingface.co/CodeGoat24/UnifiedReward-2.0-qwen3vl-32b) (optional, not used in the paper) | `UNIFIED_REWARD_API_ADDRESS` (port 18010) |

The decoder server is optional: without `DECODER_URL` each training GPU loads
the decoder itself.

## Step 1: collect teacher data

```bash
MODEL_PATH=/PATH/TO/UniAR-SFT \
DATA_PATH=/PATH/TO/prompts.jsonl \
OUTPUT_DIR=outputs/teacher_data/hpsv2 \
REWARD_NAMES='["hpsv2_reward"]' \
DECODER_URL=http://127.0.0.1:18000 \
bash scripts/collect_teacher_data.sh
```

The SFT policy samples 4 rollouts per prompt (`NUM_GENERATIONS`), the decoder
renders them at 512x512, and the teacher scores the images. Nothing is
learned. The run writes:

```
outputs/teacher_data/hpsv2/
  manifest.jsonl          one line per rollout: prompt, task, teacher_rewards
  codes/step_0/rollout_rank0_0.pt   {"visual_codes": tensor of shape (256, 4, 4, 64)}
```

Each step saves up to `rollout_max_codes_per_step` rollouts per GPU, so a run
yields at most `NUM_GENERATIONS x (number of GPUs) x MAX_STEPS` rollouts; raise
`MAX_STEPS` to label more prompts. For GenEval or OCR Code RMs, repeat with
`REWARD_NAMES='["geneval_reward"]'` or `'["ocr_reward"]'` on prompts tagged
`geneval` / `ocr`.

## Step 2: train the Code RM

```bash
MANIFEST=outputs/teacher_data/hpsv2/manifest.jsonl \
TOKENIZER_PATH=/PATH/TO/UniAR-SFT \
OUTPUT_DIR=outputs/code_rm/hpsv2 \
bash scripts/train_code_rm.sh
```

Defaults reproduce the paper: a 16-layer, 2048-wide transformer, batch size 32
per GPU, 100 epochs, learning rate 1e-4, and a pure ListNet loss
(`--lambda` weights of earlier variants are gone; ListNet is the only loss).
Checkpoints are written every 10 epochs to `OUTPUT_DIR/epoch_N/` and always to
`OUTPUT_DIR/`, each containing `config.json`, `model.pt` and `metrics.json`.
`val_pearson` in `metrics.json` is the validation Pearson correlation with the
teacher reward.

## Step 3: Code-Space GRPO

```bash
REWARD_MODE=renderfree \
MODEL_PATH=/PATH/TO/UniAR-SFT \
DATA_PATH=/PATH/TO/prompts.jsonl \
TOKEN_REWARD_MODEL_PATH=outputs/code_rm/hpsv2 \
OUTPUT_DIR=outputs/grpo/hpsv2 \
bash scripts/train_policy.sh
```

Training never calls the decoder or a reward server. Defaults are the paper
configuration: 16,000 steps, 16 rollouts per prompt, learning rate 5e-6, KL
coefficient 0.1, DeepSpeed ZeRO-2 with bf16, on 8 GPUs (multi-node: set
`NNODES`, `NODE_RANK` and `MASTER_ADDR`). Checkpoints land in
`OUTPUT_DIR/trainer_output/checkpoint-N` and TensorBoard logs in
`OUTPUT_DIR/tensorboard`.

To also track the real HPSv2 score during training, set `HPSV2_CKPT` and
`CLIP_PATH` and pass `EXTRA_ARGS=(--eval_hpsv2 true --eval_hpsv2_frequency 100)`.
This decodes four rollouts on rank 0 for logging only.

Train one specialist per Code RM (HPSv2, OCR, GenEval), each with prompts of
its domain.

## Step 4: Code-Space MOPD

List the three specialists in `configs/mopd_teachers.json`:

```json
{
  "base": "/PATH/TO/UniAR-SFT",
  "default": {"full_checkpoint": "/PATH/TO/outputs/grpo/hpsv2/trainer_output/checkpoint-16000"},
  "routes": {
    "ocr":     {"full_checkpoint": "/PATH/TO/outputs/grpo/ocr/trainer_output/checkpoint-16000"},
    "geneval": {"full_checkpoint": "/PATH/TO/outputs/grpo/geneval/trainer_output/checkpoint-16000"}
  }
}
```

`general` prompts go to the default teacher; `ocr` and `geneval` prompts go to
their specialist. Each teacher is a frozen UniAR checkpoint: one stays on the
GPU and the others are held on CPU and swapped in, so the step needs memory for
the student, the reference model and one teacher.

```bash
REWARD_MODE=opd \
MODEL_PATH=/PATH/TO/UniAR-SFT \
DATA_PATH=/PATH/TO/prompts.jsonl \
OPD_TEACHERS_FILE=configs/mopd_teachers.json \
MAX_STEPS=1000 \
OUTPUT_DIR=outputs/mopd \
bash scripts/train_policy.sh
```

The student starts from the SFT policy and takes the same rollout and optimizer
settings as Code-Space GRPO. The teacher-student log-prob gap is clipped to
`--opd_advantage_clip` (5.0).

### Baseline: mixed Code RMs

`REWARD_MODE=mixed` runs Code-Space GRPO with one Code RM per domain instead of
a single Code RM. Fill in `configs/mixed_reward_routes.json` with the three
Code RMs and launch with `MIXED_REWARD_ROUTES_FILE=configs/mixed_reward_routes.json`.

## Evaluation

Generate images for a benchmark, then score them with the benchmark's own
evaluation tool:

```bash
BENCHMARK=geneval MODEL_PATH=/PATH/TO/UniAR-SFT OUTPUT_DIR=outputs/eval \
bash scripts/generate_benchmark.sh
```

`eval/prompts/` holds the prompt sets and `scripts/generate_benchmark.sh` the
sampling settings used in the paper (512x512 with 2x upsampling for GenEval,
DPG, HPSv2 Benchmark and TIIF; 704x1280 for OneIG and LongText).

| Benchmark | Scoring |
|---|---|
| HPSv2 Benchmark | `HPSV2_CKPT=... CLIP_PATH=... python eval/score_hpsv2_bench.py --run_dir outputs/eval/hpsv2_bench --output_dir outputs/eval/scores` |
| GenEval | `python eval/convert_structure/geneval.py --run_dir outputs/eval/geneval`, then the GenEval evaluator with the Mask2Former checkpoint |
| OneIG | `python eval/convert_structure/oneig.py --run_dir outputs/eval/oneig`, then the OneIG-Benchmark text scoring script |
| LongText | `python eval/convert_structure/longtext.py --run_dir outputs/eval/longtext`, then the X-Omni text-benchmark scorer |
| DPG-Bench | the DPG-Bench `compute_dpg_bench.py` script |
| TIIF-Bench | the TIIF-Bench evaluator (needs a GPT-4o-compatible API) |

## Monitoring

TensorBoard scalars to watch during Code-Space GRPO:

- `reward`: mean Code RM score. A rise together with a falling real HPSv2 score
  (`eval/real_hpsv2_mean`) indicates reward hacking.
- `reward_std`: within-prompt reward spread. Values near 0 mean the Code RM
  cannot separate the rollouts and the GRPO advantage vanishes.
- `kl`: policy divergence from the SFT reference. A jump calls for a lower
  learning rate or a higher `BETA`.
- `opd/abs_logp_diff` (MOPD): mean absolute teacher-student log-prob gap.

If the reward rises but image quality drops, collect on-policy rollouts as
additional teacher data and retrain the Code RM.

## License

This project is released under the [Apache License 2.0](LICENSE).

## Acknowledgements

This repository builds on [UniAR](https://github.com/ShareLab-SII/UniAR) and
[Hugging Face TRL](https://github.com/huggingface/trl), both Apache-2.0. The
teacher rewards and benchmarks come from HPSv2, GenEval, EasyOCR, DPG-Bench,
OneIG-Benchmark, TIIF-Bench and BLIP3o-60k.
