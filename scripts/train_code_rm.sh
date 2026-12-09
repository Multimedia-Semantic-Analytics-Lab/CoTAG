#!/usr/bin/env bash
# Train a Code RM with ListNet on teacher-labelled rollouts.
#
# Required env:
#   MANIFEST        manifest.jsonl written by scripts/collect_teacher_data.sh
#   TOKENIZER_PATH  UniAR-SFT checkpoint (provides the tokenizer)
#   OUTPUT_DIR      checkpoint directory (config.json, model.pt, metrics.json)
# Optional env:
#   NPROC_PER_NODE, MASTER_PORT, EXTRA_ARGS
#                   e.g. EXTRA_ARGS=(--reward-names-json '["hpsv2_reward"]')
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/train/rl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

MANIFEST="${MANIFEST:?set MANIFEST to the token reward manifest JSONL}"
TOKENIZER_PATH="${TOKENIZER_PATH:?set TOKENIZER_PATH to the UniAR-SFT checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29501}"
EXTRA_ARGS=()

torchrun --nproc_per_node "${NPROC_PER_NODE}" --master_port "${MASTER_PORT}" \
    -m token_reward.train \
    --manifest "${MANIFEST}" \
    --tokenizer-path "${TOKENIZER_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --bf16 \
    --save-every-epochs 10 \
    --num-workers 8 \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
