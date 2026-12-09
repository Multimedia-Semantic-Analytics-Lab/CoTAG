#!/usr/bin/env bash
# Sample images for one benchmark with inference/generate_batch.py.
#
# Usage:
#   BENCHMARK=<geneval|dpg|hpsv2_bench|longtext|oneig> MODEL_PATH=<UniAR ckpt> \
#   OUTPUT_DIR=<dir> [RUN_NAME=<name>] [NPROC_PER_NODE=1] bash scripts/generate_benchmark.sh
#
# Writes <OUTPUT_DIR>/<RUN_NAME>/<idx:05d>/samples/<sample:04d>.png plus metadata.json.
# Settings per benchmark follow the paper; override them through the *_ env vars.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

BENCHMARK="${BENCHMARK:?set BENCHMARK to geneval, dpg, hpsv2_bench, longtext or oneig}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the UniAR checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
RUN_NAME="${RUN_NAME:-${BENCHMARK}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29600}"

case "${BENCHMARK}" in
    geneval)     PROMPTS=eval/prompts/geneval_long.jsonl; AR_H=512;  AR_W=512;  UPS=2.0; SAMPLES=4; CFG=2.5 ;;
    dpg)         PROMPTS=eval/prompts/dpg.jsonl;          AR_H=512;  AR_W=512;  UPS=2.0; SAMPLES=1; CFG=2.5 ;;
    hpsv2_bench) PROMPTS=eval/prompts/hpsv2_bench.jsonl;  AR_H=512;  AR_W=512;  UPS=2.0; SAMPLES=1; CFG=2.5 ;;
    tiif)        PROMPTS=eval/prompts/tiif.jsonl;         AR_H=512;  AR_W=512;  UPS=2.0; SAMPLES=1; CFG=2.5 ;;
    longtext)    PROMPTS=eval/prompts/longtext.jsonl;      AR_H=704;  AR_W=1280; UPS=1.0; SAMPLES=4; CFG=2.0 ;;
    oneig)       PROMPTS=eval/prompts/oneig.jsonl;         AR_H=704;  AR_W=1280; UPS=1.0; SAMPLES=4; CFG=2.0 ;;
    *) echo "unknown BENCHMARK: ${BENCHMARK}"; exit 1 ;;
esac

accelerate launch --num_processes "${NPROC_PER_NODE}" --main_process_port "${MASTER_PORT}" \
    inference/generate_batch.py \
    --model_path "${MODEL_PATH}" \
    --data_path "${PROMPTS}" \
    --output_path "${OUTPUT_DIR}" \
    --run_name "${RUN_NAME}" \
    --ar_height "${AR_H}" --ar_width "${AR_W}" \
    --upsampling_ratio "${UPS}" \
    --samples_per_prompt "${SAMPLES}" \
    --batch_size 8 \
    --temperature 0.1 \
    --cfg "${CFG}" \
    --attn "${ATTN_IMPLEMENTATION:-eager}"
