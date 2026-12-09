"""CoTAG post-training in native code space.

Single accelerate/DeepSpeed entry. ``--reward_mode`` selects what scores the
policy's BSQ code rollouts:

  - ``render``:     rollout -> BSQ codes -> decoder -> image -> image-space
                    teacher reward(s) (HPSv2 / GenEval / OCR / UnifiedReward).
                    With ``--learning_rate 0`` and ``--rollout_codes_save_dir``
                    this only collects teacher-labelled data for Code RM training.
  - ``renderfree``: rollout -> BSQ codes -> Code RM (``token_reward``). The
                    decoder is never called. This is Code-Space GRPO.
  - ``mixed``:      rollout -> BSQ codes -> one Code RM per prompt task.
  - ``opd``:        rollout -> BSQ codes -> log-prob of the routed specialist
                    teacher. This is Code-Space MOPD.

Usage:
    accelerate launch --config_file scripts/accelerate_configs/deepspeed_zero2.yaml \
        --num_processes 8 train/rl/stage3_grpo.py \
        --model_name_or_path /path/to/UniAR-SFT \
        --data_path data/rl_demo/demo_mix.yaml \
        --reward_mode renderfree \
        --token_reward_model_path /path/to/code_rm \
        --output_dir outputs/run
"""

import functools
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

os.environ.setdefault("WANDB_DISABLE_CODE", "true")
os.environ.setdefault("WANDB_CONSOLE", "off")
os.environ.setdefault("WANDB_LOG_MODEL", "false")
os.environ.setdefault("WANDB_WATCH", "false")
os.environ.setdefault("WANDB__DISABLE_STATS", "true")

_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT = _SCRIPT_DIR.parents[1]
for _p in [_ROOT, _SCRIPT_DIR, _SCRIPT_DIR / "trl"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

from trl import (
    GRPOConfig,
    UniARGRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_quantization_config,
    get_peft_config,
)
from transformers import AutoProcessor
from uniar import UniARForConditionalGeneration
from dataset import RLDataset
from reward_funcs import hpsv2_reward, ocr_reward, geneval_reward, unified_reward, token_reward

logger = logging.getLogger(__name__)

# torch>=2.6 defaults to weights_only=True, which rejects DeepSpeed/Trainer
# checkpoints that store non-tensor objects.
_original_torch_load = torch.load
@functools.wraps(_original_torch_load)
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

TEACHER_REWARDS = {
    "hpsv2_reward": hpsv2_reward,
    "geneval_reward": geneval_reward,
    "ocr_reward": ocr_reward,
    "unified_reward": unified_reward,
}
TEACHER_REWARD_ENV = {
    "hpsv2_reward": "HPSV2_API_ADDRESS",
    "geneval_reward": "GENEVAL_API_ADDRESS",
    "ocr_reward": "OCR_API_ADDRESS",
    "unified_reward": "UNIFIED_REWARD_API_ADDRESS",
}


class RealHPSv2Evaluator:
    """Scores decoded rollouts with HPSv2 to monitor the reward model.

    Loaded only on rank 0 when --eval_hpsv2 is enabled. Does not affect training.
    """

    def __init__(self, decoder_path: str, hpsv2_ckpt: str, clip_path: str, device: torch.device):
        from uniar import UniARVisualDecoder

        self.device = device
        logger.info("[eval_hpsv2] Loading decoder...")
        self.decoder = UniARVisualDecoder.from_pretrained(decoder_path, device=device)
        # Keep the denoising batch/RNG unchanged, but decode VAE activations one
        # image at a time. A 20-image eval batch otherwise needs a 10 GiB VAE
        # activation after the policy and reward models are already resident.
        self.decoder.pipeline.vae.enable_slicing()
        logger.info("[eval_hpsv2] VAE slicing enabled")

        logger.info("[eval_hpsv2] Loading HPSv2 scorer...")
        _rl_root = Path(__file__).resolve().parent
        _hpsv2_dir = _rl_root / "reward_server" / "hpsv2"
        import sys as _sys
        _sys.path.insert(0, str(_hpsv2_dir))
        from scorer import HPSv2

        class _Args:
            pass
        args = _Args()
        args.hps_ckpt_path = hpsv2_ckpt
        args.clip_path = clip_path
        self.hpsv2_scorer = HPSv2(args)
        self.hpsv2_scorer.load_to_device(device)
        logger.info("[eval_hpsv2] Ready.")

    @torch.no_grad()
    def evaluate(self, visual_codes: torch.Tensor, prompts: list, ar_height: int = 512, ar_width: int = 512,
                 save_dir: str = None, step: int = 0):
        """Decode visual codes -> images -> HPSv2 scores. Optionally save images."""
        indexes = self.decoder.bsq_encoder.bsq.codes_to_indexes(visual_codes.to(self.device))
        images = self.decoder.decode(indexes, ar_height=ar_height, ar_width=ar_width)
        scores = self.hpsv2_scorer(prompts, images)

        if save_dir:
            step_dir = Path(save_dir) / f"step_{step}"
            step_dir.mkdir(parents=True, exist_ok=True)
            n_save = min(8, len(images))
            for i in range(n_save):
                images[i].save(step_dir / f"{i:02d}_score{scores[i]:.4f}.png")

        for img in images:
            try:
                img.close()
            except Exception:
                pass
        return [float(s) for s in scores]


class Stage3GRPOTrainer(UniARGRPOTrainer):
    """UniARGRPOTrainer plus periodic real-HPSv2 monitoring and image logging."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Override to run deferred eval_hpsv2 after training step completes."""
        self._pending_eval_hpsv2 = None
        loss = super().training_step(model, inputs, num_items_in_batch)
        # Run deferred eval with barriers to prevent NCCL timeout
        if self._pending_eval_hpsv2 is not None:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.barrier()
            if self.accelerator.is_main_process:
                try:
                    data = self._pending_eval_hpsv2
                    self.eval_real_hpsv2(
                        data["visual_codes"].to(self.accelerator.device),
                        data["predicted_rewards"],
                        data["prompts"],
                    )
                except Exception as e:
                    logger.warning(f"[eval_hpsv2] Deferred eval error: {e}")
            if dist.is_initialized():
                dist.barrier()
            self._pending_eval_hpsv2 = None
        return loss

    def _calculate_rewards(self, inputs, prompts, completions, images, visual_codes=None, visual_mask=None):
        """Override to capture rewards and run real HPSv2 eval."""
        rewards_per_func, this_node_rewards_per_func, reward_components, per_token_teacher_logps = super()._calculate_rewards(
            inputs, prompts, completions, images, visual_codes=visual_codes, visual_mask=visual_mask,
        )

        # Real HPSv2 eval: defer to after collectives by saving data for later
        # ALL ranks must set _pending_eval_hpsv2 so they all enter the barrier together
        # Use _eval_hpsv2_enabled (set on ALL ranks) instead of checking evaluator object (rank 0 only)
        should_eval = (
            getattr(self, "_eval_hpsv2_enabled", False)
            and visual_codes is not None
            and self.state.global_step > 0
            and self.state.global_step % self._eval_hpsv2_frequency == 0
        )
        if should_eval:
            if self.accelerator.is_main_process:
                n_eval = min(4, len(prompts))
                self._pending_eval_hpsv2 = {
                    "visual_codes": visual_codes[:n_eval].detach().cpu(),
                    "predicted_rewards": this_node_rewards_per_func[:n_eval, 0].detach().cpu(),
                    "prompts": prompts[:n_eval],
                }
            else:
                self._pending_eval_hpsv2 = True

        return rewards_per_func, this_node_rewards_per_func, reward_components, per_token_teacher_logps

    def log_rollout_images(self, decoded_images, rewards_per_func, inputs, save_dir=None):
        """Save rollout images + log to tensorboard."""
        super().log_rollout_images(decoded_images, rewards_per_func, inputs, save_dir=save_dir)

        # Log a few images to tensorboard
        if self.accelerator.is_main_process and hasattr(self, "_tb_writer"):
            try:
                import numpy as np
                from torch.utils.tensorboard import SummaryWriter
                writer = self._get_tb_writer()
                if writer is None:
                    return
                n_images = min(4, len(decoded_images))
                for i in range(n_images):
                    img = decoded_images[i]
                    img_array = np.array(img).transpose(2, 0, 1)  # HWC -> CHW
                    writer.add_image(
                        f"rollout/sample_{i}",
                        img_array,
                        global_step=self.state.global_step,
                    )
            except Exception as e:
                logger.warning(f"Failed to log images to tensorboard: {e}")

    def _get_tb_writer(self):
        """Get the tensorboard writer from the trainer's log backend."""
        if hasattr(self, "_cached_tb_writer"):
            return self._cached_tb_writer
        for callback in self.callback_handler.callbacks:
            if hasattr(callback, "tb_writer"):
                self._cached_tb_writer = callback.tb_writer
                return callback.tb_writer
        self._cached_tb_writer = None
        return None

    def eval_real_hpsv2(self, visual_codes, predicted_rewards, prompts):
        """Compute real HPSv2 and log bias/correlation metrics. Only runs on rank 0."""
        if not hasattr(self, "_real_hpsv2_evaluator") or self._real_hpsv2_evaluator is None:
            return
        if not self.accelerator.is_main_process:
            return
        if self.state.global_step % self._eval_hpsv2_frequency != 0:
            return

        try:
            save_dir = None
            if getattr(self, "_eval_hpsv2_save_images", True) and self.args.output_dir:
                save_dir = os.path.join(self.args.output_dir, "eval_hpsv2_images")
            real_scores = self._real_hpsv2_evaluator.evaluate(
                visual_codes, prompts,
                ar_height=self.model.image_height,
                ar_width=self.model.image_width,
                save_dir=save_dir,
                step=self.state.global_step,
            )
            real_rewards = torch.tensor(real_scores, dtype=torch.float32)
            pred_rewards = predicted_rewards.float().cpu()

            real_mean = real_rewards.mean().item()
            real_std = real_rewards.std().item()
            pred_mean = pred_rewards.mean().item()
            bias = pred_mean - real_mean

            # Spearman rank correlation (group-wise)
            from scipy.stats import spearmanr
            num_gen = self.num_generations
            correlations = []
            for i in range(0, len(real_rewards), num_gen):
                group_real = real_rewards[i:i+num_gen].numpy()
                group_pred = pred_rewards[i:i+num_gen].numpy()
                if len(group_real) >= 2 and group_real.std() > 0:
                    corr, _ = spearmanr(group_real, group_pred)
                    if not torch.isnan(torch.tensor(corr)):
                        correlations.append(corr)
            rank_corr = sum(correlations) / len(correlations) if correlations else 0.0

            writer = self._get_tb_writer()
            if writer:
                step = self.state.global_step
                writer.add_scalar("eval/real_hpsv2_mean", real_mean, step)
                writer.add_scalar("eval/real_hpsv2_std", real_std, step)
                writer.add_scalar("eval/reward_bias", bias, step)
                writer.add_scalar("eval/rank_correlation", rank_corr, step)

            if self.state.global_step % (self._eval_hpsv2_frequency * 5) == 0:
                logger.info(
                    f"[eval_hpsv2] step={self.state.global_step} "
                    f"real_mean={real_mean:.4f} pred_mean={pred_mean:.4f} "
                    f"bias={bias:.4f} rank_corr={rank_corr:.3f}"
                )
        except Exception as e:
            logger.warning(f"[eval_hpsv2] Failed at step {self.state.global_step}: {e}")


@dataclass
class Stage3ScriptArguments(ScriptArguments):
    data_path: Optional[str] = field(default=None)
    prompt_key: Optional[str] = field(default="instruction")
    image_width: Optional[int] = field(default=512)
    image_height: Optional[int] = field(default=512)
    reward_mode: Optional[str] = field(
        default="renderfree",
        metadata={"help": "Reward mode: 'render' | 'renderfree' | 'mixed' | 'opd'"},
    )
    reward_function_names_str: Optional[str] = field(
        default='["hpsv2_reward"]',
        metadata={"help": "render mode only: JSON list of teacher reward names "
                          "(hpsv2_reward, geneval_reward, ocr_reward, unified_reward)"},
    )
    reward_weights_str: Optional[str] = field(
        default=None,
        metadata={"help": "render mode only: JSON list of weights, one per teacher reward"},
    )
    hpsv2_url: Optional[str] = field(default=None, metadata={"help": "render mode only: HPSv2 server address"})
    decoder_url: Optional[str] = field(
        default=None,
        metadata={"help": "render mode only: decoder server address. If unset, the decoder "
                          "is loaded in-process on each training GPU"},
    )
    mixed_reward_routes_file: Optional[str] = field(
        default=None, metadata={"help": "mixed mode only: routes JSON file"})
    opd_teachers_file: Optional[str] = field(
        default=None, metadata={"help": "opd mode only: teacher JSON file"})
    opd_teacher_mode: Optional[str] = field(
        default="onehot", metadata={"help": "opd mode only: onehot (task-routed) | uniform"})
    opd_signal_mode: Optional[str] = field(
        default="per_token", metadata={"help": "opd mode only: per_token | trajectory"})
    skip_final_save: bool = field(default=False)
    # Real HPSv2 eval monitoring (code-space modes only)
    eval_hpsv2: bool = field(default=False, metadata={"help": "Enable real HPSv2 monitoring during code-space training"})
    eval_hpsv2_frequency: int = field(default=10, metadata={"help": "Compute real HPSv2 every N steps"})
    eval_hpsv2_decoder_path: Optional[str] = field(default=None, metadata={"help": "Path to decoder (defaults to model path)"})
    eval_hpsv2_ckpt: Optional[str] = field(
        default_factory=lambda: os.environ.get("HPSV2_CKPT"),
        metadata={"help": "HPSv2 checkpoint (.pt)"},
    )
    eval_hpsv2_clip_path: Optional[str] = field(
        default_factory=lambda: os.environ.get("CLIP_PATH"),
        metadata={"help": "CLIP ViT-H/14 checkpoint (.bin)"},
    )
    eval_hpsv2_save_images: bool = field(default=False, metadata={"help": "Save decoded images during eval"})


def _resolve_path(path: str, what: str) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = _ROOT / p
    if not p.is_file():
        raise SystemExit(f"{what} not found: {p}")
    return p


def _wait_for_reward_servers(reward_funcs, timeout_s: int = 600):
    import requests
    import time

    for func in reward_funcs:
        address = os.environ.get(TEACHER_REWARD_ENV.get(func.__name__, ""))
        if not address:
            continue
        elapsed = 0
        while elapsed < timeout_s:
            try:
                requests.get(f"{address}/health", timeout=5).raise_for_status()
                break
            except Exception:
                time.sleep(5)
                elapsed += 5
        else:
            raise SystemExit(f"{func.__name__} server at {address} not ready after {timeout_s}s")
        logger.info(f"{func.__name__} server ready at {address}")


def main(script_args, training_args, model_args):
    # Bind before model loading, which precedes Trainer/Accelerate creation.
    # An unqualified .to("cuda") can otherwise allocate on GPU 0 in every rank.
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    # Set reward env vars based on mode
    if script_args.reward_mode == "render":
        if script_args.hpsv2_url:
            os.environ["HPSV2_API_ADDRESS"] = script_args.hpsv2_url
        if script_args.decoder_url:
            decoder_config_path = os.path.join(training_args.output_dir, "decoder_config.json")
            os.makedirs(training_args.output_dir, exist_ok=True)
            with open(decoder_config_path, "w") as f:
                json.dump([script_args.decoder_url], f)
            training_args.decoder_gpu_urls = decoder_config_path
        # If no decoder_url, local decoder mode is used (trainer loads UniARVisualDecoder)
        _wait_for_reward_servers(training_args.reward_funcs)

    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        torch_dtype="auto",
        output_loading_info=False,
        ignore_mismatched_sizes=True,
        _attn_implementation=model_args.attn_implementation,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        training_args.model_init_kwargs["device_map"] = get_kbit_device_map()
        training_args.model_init_kwargs["quantization_config"] = quantization_config

    model = UniARForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path, **training_args.model_init_kwargs,
    )
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(model_dtype).to(device)

    model.image_height = script_args.image_height
    model.image_width = script_args.image_width

    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path, padding_side='left')

    # LoRA: PEFT wrapping happens inside the trainer (prepare_peft_model), which
    # freezes base weights. The blanket requires_grad_(True) here must only run
    # for full fine-tuning, otherwise it would unfreeze the base under PEFT.
    peft_config = get_peft_config(model_args)
    if peft_config is None:
        model.requires_grad_(True)
    else:
        model.requires_grad_(False)
        print(f"[stage3] PEFT/LoRA enabled: r={model_args.lora_r} alpha={model_args.lora_alpha} "
              f"targets={model_args.lora_target_modules}", flush=True)
    model.visual.eval()
    model.visual.requires_grad_(False)

    downsample_factor = model.config.vision_config.patch_size * model.config.vision_config.spatial_merge_size
    train_dataset = RLDataset(
        data_path=script_args.data_path,
        prompt_key=script_args.prompt_key,
        processor=processor,
        ar_height=script_args.image_height,
        ar_width=script_args.image_width,
        downsample_factor=downsample_factor,
    )

    trainer = Stage3GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=training_args.reward_funcs,
        train_dataset=train_dataset,
        eval_dataset=None,
        peft_config=peft_config,
    )

    # Setup real HPSv2 eval monitoring (code-space modes only, rank 0 only)
    trainer._real_hpsv2_evaluator = None
    trainer._eval_hpsv2_frequency = script_args.eval_hpsv2_frequency
    trainer._eval_hpsv2_save_images = script_args.eval_hpsv2_save_images
    trainer._pending_eval_hpsv2 = None
    # _eval_hpsv2_enabled must be set on ALL ranks so they all enter barrier together
    trainer._eval_hpsv2_enabled = script_args.eval_hpsv2 and script_args.reward_mode != "render"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if script_args.eval_hpsv2 and script_args.reward_mode != "render":
        if not script_args.eval_hpsv2_ckpt or not script_args.eval_hpsv2_clip_path:
            raise SystemExit("--eval_hpsv2 needs --eval_hpsv2_ckpt and --eval_hpsv2_clip_path "
                             "(or HPSV2_CKPT / CLIP_PATH env vars)")
        if local_rank == 0:
            decoder_path = script_args.eval_hpsv2_decoder_path or model_args.model_name_or_path
            try:
                trainer._real_hpsv2_evaluator = RealHPSv2Evaluator(
                    decoder_path=decoder_path,
                    hpsv2_ckpt=script_args.eval_hpsv2_ckpt,
                    clip_path=script_args.eval_hpsv2_clip_path,
                    device=torch.device(device),
                )
            except Exception as e:
                logger.warning(f"[eval_hpsv2] Failed to load evaluator: {e}")

    resume = training_args.resume_from_checkpoint
    if isinstance(resume, str) and resume.lower() in ("false", "none", ""):
        resume = False
    trainer.train(resume_from_checkpoint=resume)

    if not script_args.skip_final_save:
        trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = TrlParser((Stage3ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    os.makedirs(training_args.output_dir, exist_ok=True)
    torch.save({
        "script_args": script_args.__dict__,
        "training_args": training_args.__dict__,
        "model_args": model_args.__dict__,
    }, os.path.join(training_args.output_dir, "args.pt"))

    # Resolve reward functions based on mode
    if script_args.reward_mode == "render":
        names = json.loads(script_args.reward_function_names_str)
        unknown = [n for n in names if n not in TEACHER_REWARDS]
        if unknown:
            raise SystemExit(f"Unknown teacher reward(s) {unknown}; choose from {sorted(TEACHER_REWARDS)}")
        training_args.reward_funcs = [TEACHER_REWARDS[n] for n in names]
        if script_args.reward_weights_str:
            training_args.reward_weights = json.loads(script_args.reward_weights_str)
            if len(training_args.reward_weights) != len(names):
                raise SystemExit("reward_weights_str must have one weight per reward function")
        else:
            training_args.reward_weights = [1.0] * len(names)
        missing = [
            f"{TEACHER_REWARD_ENV[n]} (for {n})"
            for n in names
            if not os.environ.get(TEACHER_REWARD_ENV[n])
        ]
        if missing:
            raise SystemExit(
                "render mode needs the image-space reward servers; unset: "
                + ", ".join(missing)
                + ". See scripts/run_reward_server.sh"
            )
    elif script_args.reward_mode == "renderfree":
        training_args.reward_funcs = [token_reward]
        training_args.reward_weights = [1.0]
    elif script_args.reward_mode == "mixed":
        from mixed_reward_func import mixed_token_reward
        if not script_args.mixed_reward_routes_file:
            raise SystemExit("reward_mode=mixed needs --mixed_reward_routes_file")
        os.environ["MIXED_REWARD_ROUTES_JSON"] = _resolve_path(
            script_args.mixed_reward_routes_file, "mixed routes file").read_text(encoding="utf-8")
        training_args.reward_funcs = [mixed_token_reward]
        training_args.reward_weights = [1.0]
    elif script_args.reward_mode == "opd":
        from opd_reward_func import opd_token_reward
        if not script_args.opd_teachers_file:
            raise SystemExit("reward_mode=opd needs --opd_teachers_file")
        os.environ["OPD_TEACHERS_JSON"] = _resolve_path(
            script_args.opd_teachers_file, "OPD teachers file").read_text(encoding="utf-8")
        os.environ["OPD_TEACHER_MODE"] = script_args.opd_teacher_mode
        os.environ["OPD_SIGNAL_MODE"] = script_args.opd_signal_mode
        training_args.reward_funcs = [opd_token_reward]
        training_args.reward_weights = [1.0]
    else:
        raise SystemExit(f"Unknown reward_mode: {script_args.reward_mode}")

    main(script_args, training_args, model_args)
