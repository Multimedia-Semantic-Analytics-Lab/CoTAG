#!/usr/bin/env bash
# Policy post-training in code space with a single accelerate/DeepSpeed entry.
#
#   REWARD_MODE=renderfree  Code-Space GRPO: one Code RM scores every rollout
#   REWARD_MODE=mixed       GRPO with one Code RM per prompt task (baseline)
#   REWARD_MODE=opd         Code-Space MOPD: specialist teachers score the rollouts
#
# Required env:
#   MODEL_PATH     UniAR-SFT checkpoint
#   DATA_PATH      prompt .jsonl or dataset-mix .yaml (records carry a "task" field)
#   OUTPUT_DIR     run directory
#   and per mode:
#     renderfree   TOKEN_REWARD_MODEL_PATH   Code RM checkpoint
#     mixed        MIXED_REWARD_ROUTES_FILE  e.g. configs/mixed_reward_routes.json
#     opd          OPD_TEACHERS_FILE         e.g. configs/mopd_teachers.json
# Optional env (defaults are the paper configuration):
#   LR BETA MAX_STEPS SAVE_STEPS NUM_GENERATIONS PER_DEVICE_BS GRAD_ACC TEMPERATURE
#   ATTN_IMPLEMENTATION DATALOADER_NUM_WORKERS NPROC_PER_NODE NNODES NODE_RANK
#   MASTER_ADDR MASTER_PORT RESUME_FROM_CHECKPOINT EXTRA_ARGS
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/train/rl:${REPO_ROOT}/train/rl/trl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

REWARD_MODE="${REWARD_MODE:-renderfree}"
case "${REWARD_MODE}" in
    renderfree|mixed|opd) ;;
    *) echo "REWARD_MODE must be renderfree, mixed or opd"; exit 1 ;;
esac

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the UniAR-SFT checkpoint}"
DATA_PATH="${DATA_PATH:?set DATA_PATH to a prompt .jsonl or dataset-mix .yaml}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"

LR="${LR:-5e-6}"
BETA="${BETA:-0.1}"
MAX_STEPS="${MAX_STEPS:-16000}"
SAVE_STEPS="${SAVE_STEPS:-500}"
NUM_GENERATIONS="${NUM_GENERATIONS:-16}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACC="${GRAD_ACC:-2}"
TEMPERATURE="${TEMPERATURE:-1.0}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-False}"
EXTRA_ARGS=()

MODE_ARGS=()
case "${REWARD_MODE}" in
    renderfree)
        TOKEN_REWARD_MODEL_PATH="${TOKEN_REWARD_MODEL_PATH:?set TOKEN_REWARD_MODEL_PATH to the Code RM checkpoint}"
        export TOKEN_REWARD_TOKENIZER_PATH="${MODEL_PATH}"
        MODE_ARGS+=(--token_reward_model_path "${TOKEN_REWARD_MODEL_PATH}"
                    --token_reward_tokenizer_path "${MODEL_PATH}")
        ;;
    mixed)
        MIXED_REWARD_ROUTES_FILE="${MIXED_REWARD_ROUTES_FILE:?set MIXED_REWARD_ROUTES_FILE to the routes JSON}"
        export TOKEN_REWARD_TOKENIZER_PATH="${MODEL_PATH}"
        MODE_ARGS+=(--mixed_reward_routes_file "${MIXED_REWARD_ROUTES_FILE}")
        ;;
    opd)
        OPD_TEACHERS_FILE="${OPD_TEACHERS_FILE:?set OPD_TEACHERS_FILE to the teachers JSON}"
        MODE_ARGS+=(--opd_teachers_file "${OPD_TEACHERS_FILE}")
        ;;
esac

ACCELERATE_ARGS=(
    --num_processes "$((NNODES * NPROC_PER_NODE))"
    --num_machines "${NNODES}"
    --machine_rank "${NODE_RANK}"
    --main_process_ip "${MASTER_ADDR}"
    --main_process_port "${MASTER_PORT}"
)
TRAIN_ARGS=(
    --model_name_or_path "${MODEL_PATH}"
    --attn_implementation "${ATTN_IMPLEMENTATION}"
    --data_path "${DATA_PATH}"
    --image_width 512
    --image_height 512
    --reward_mode "${REWARD_MODE}"
    --temperature "${TEMPERATURE}"
    --num_generations "${NUM_GENERATIONS}"
    --max_steps "${MAX_STEPS}"
    --save_strategy steps
    --save_steps "${SAVE_STEPS}"
    --output_dir "${OUTPUT_DIR}/trainer_output"
    --learning_rate "${LR}"
    --lr_scheduler_type linear
    --weight_decay 0.0
    --gradient_accumulation_steps "${GRAD_ACC}"
    --per_device_train_batch_size "${PER_DEVICE_BS}"
    --beta "${BETA}"
    --deepspeed configs/deepspeed_zero2.json
    --gradient_checkpointing true
    --max_prompt_length 512
    --max_completion_length 256
    --loss_type grpo
    --loss_use_float true
    --bsq_loss_normalize false
    --logits_use_temperature true
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
    --dataloader_persistent_workers true
    --logging_steps 1
    --bf16 true
    --report_to tensorboard
    --logging_dir "${OUTPUT_DIR}/tensorboard"
    --resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}"
)

accelerate launch "${ACCELERATE_ARGS[@]}" train/rl/stage3_grpo.py \
    "${TRAIN_ARGS[@]}" "${MODE_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
