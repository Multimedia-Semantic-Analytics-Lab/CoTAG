#!/usr/bin/env bash
# Collect teacher-labelled rollouts for Code RM training.
#
# The SFT policy samples rollouts, the decoder renders them, and an image-space
# teacher reward scores the images. Nothing is learned (learning rate 0): the
# run only writes <OUTPUT_DIR>/manifest.jsonl and <OUTPUT_DIR>/codes/**/*.pt.
#
# Required env:
#   MODEL_PATH    UniAR-SFT checkpoint
#   DATA_PATH     prompt .jsonl or dataset-mix .yaml
#   OUTPUT_DIR    where the manifest and codes are written
#   the *_API_ADDRESS of every teacher reward (see scripts/run_reward_server.sh)
# Optional env:
#   REWARD_NAMES  JSON list of teacher rewards (default '["hpsv2_reward"]')
#   DECODER_URL   decoder server address; unset loads the decoder on each training GPU
#   MAX_STEPS, NUM_GENERATIONS, NPROC_PER_NODE, EXTRA_ARGS
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/train/rl:${REPO_ROOT}/train/rl/trl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the UniAR-SFT checkpoint}"
DATA_PATH="${DATA_PATH:?set DATA_PATH to a prompt .jsonl or dataset-mix .yaml}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
REWARD_NAMES="${REWARD_NAMES:-[\"hpsv2_reward\"]}"
DECODER_URL="${DECODER_URL:-}"
MAX_STEPS="${MAX_STEPS:-1000}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
EXTRA_ARGS=()

mkdir -p "${OUTPUT_DIR}"

ACCELERATE_ARGS=(
    --num_processes "${NPROC_PER_NODE}"
    --main_process_port "${MASTER_PORT}"
)
TRAIN_ARGS=(
    --model_name_or_path "${MODEL_PATH}"
    --attn_implementation "${ATTN_IMPLEMENTATION:-eager}"
    --data_path "${DATA_PATH}"
    --image_width 512
    --image_height 512
    --reward_mode render
    --reward_function_names_str "${REWARD_NAMES}"
    --temperature 1.0
    --num_generations "${NUM_GENERATIONS}"
    --max_steps "${MAX_STEPS}"
    --learning_rate 0
    --beta 0.0
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 1
    --save_strategy no
    --skip_final_save true
    --rollout_codes_save_dir "${OUTPUT_DIR}"
    --rollout_codes_save_frequency 1
    --rollout_max_codes_per_step 256
    --deepspeed configs/deepspeed_zero2.json
    --gradient_checkpointing true
    --max_prompt_length 512
    --max_completion_length 256
    --loss_type grpo
    --loss_use_float true
    --bsq_loss_normalize false
    --logits_use_temperature true
    --logging_steps 1
    --bf16 true
    --report_to none
    --output_dir "${OUTPUT_DIR}/trainer_output"
)
if [ -n "${DECODER_URL}" ]; then
    TRAIN_ARGS+=(--decoder_url "${DECODER_URL}")
fi

accelerate launch "${ACCELERATE_ARGS[@]}" train/rl/stage3_grpo.py \
    "${TRAIN_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
