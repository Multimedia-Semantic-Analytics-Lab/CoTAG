#!/usr/bin/env bash
# Start one image-space reward server, the UnifiedReward judge, or the decoder server.
#
# Usage:
#   bash scripts/run_reward_server.sh <hpsv2|geneval|ocr|unified_reward|decode> [gpu_ids]
#
#   gpu_ids   comma-separated CUDA device ids (default: 0)
#
# Ports (override with <NAME>_PORT):
#   hpsv2 18011   geneval 18012   ocr 18013   unified_reward 18010   decode 18000 (+ i per GPU)
#
# Point the training entry at a server through its address env var, e.g.
#   export HPSV2_API_ADDRESS=http://<host>:18011
set -euo pipefail

NAME="${1:-}"
GPUS="${2:-0}"
if [ -z "${NAME}" ]; then
    echo "Usage: $0 <hpsv2|geneval|ocr|unified_reward|decode> [gpu_ids]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_ROOT="${REPO_ROOT}/train/rl/reward_server"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/train/rl:${EXTRA_PYTHONPATH:-}${EXTRA_PYTHONPATH:+:}${PYTHONPATH:-}"

# gunicorn assigns one worker per entry of GPU_IDS (see gunicorn.conf.py); without
# gunicorn a single Flask process is started on the first listed GPU.
start_flask_server() {  # <dir> <port>
    local dir="$1" port="$2"
    if command -v gunicorn >/dev/null 2>&1; then
        exec gunicorn -c gunicorn.conf.py --bind "0.0.0.0:${port}" server:app
    fi
    exec python -c "from server import app; import os; app.run('0.0.0.0', int(os.environ.get('PORT')), threaded=False)"
}

case "${NAME}" in
    hpsv2)
        # HPSV2_CKPT: HPS_v2.1_compressed.pt   CLIP_PATH: open_clip_pytorch_model.bin of CLIP-ViT-H-14
        export HPSV2_CKPT="${HPSV2_CKPT:?HPSV2_CKPT must point to HPS_v2.1_compressed.pt}"
        export CLIP_PATH="${CLIP_PATH:?CLIP_PATH must point to the CLIP-ViT-H-14 open_clip weights}"
        export PORT="${HPSV2_PORT:-18011}"
        export NUM_DEVICES="$(awk -F, '{print NF}' <<< "${GPUS}")"
        export GPU_IDS="[${GPUS}]"
        if ! command -v gunicorn >/dev/null 2>&1; then
            export CUDA_VISIBLE_DEVICES="${GPUS%%,*}"
        fi
        cd "${SERVER_ROOT}/hpsv2"
        start_flask_server "${SERVER_ROOT}/hpsv2" "${PORT}"
        ;;

    geneval)
        # GENEVAL_CONFIG_PATH: mmdetection config .py
        # GENEVAL_CKPT_PATH: directory holding mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_*.pth
        # Add the mmdetection and mmcv checkouts to EXTRA_PYTHONPATH (see README).
        export GENEVAL_CONFIG_PATH="${GENEVAL_CONFIG_PATH:?GENEVAL_CONFIG_PATH must point to the mmdetection config .py}"
        export GENEVAL_CKPT_PATH="${GENEVAL_CKPT_PATH:?GENEVAL_CKPT_PATH must point to the Mask2Former checkpoint directory}"
        export PORT="${GENEVAL_PORT:-18012}"
        export NUM_DEVICES="$(awk -F, '{print NF}' <<< "${GPUS}")"
        export GPU_IDS="[${GPUS}]"
        if ! command -v gunicorn >/dev/null 2>&1; then
            export CUDA_VISIBLE_DEVICES="${GPUS%%,*}"
        fi
        cd "${SERVER_ROOT}/geneval"
        start_flask_server "${SERVER_ROOT}/geneval" "${PORT}"
        ;;

    ocr)
        # EASYOCR_MODEL_DIR: directory with the pre-downloaded EasyOCR models
        export EASYOCR_MODEL_DIR="${EASYOCR_MODEL_DIR:?EASYOCR_MODEL_DIR must point to the EasyOCR model directory}"
        export PORT="${OCR_PORT:-18013}"
        export NUM_DEVICES="$(awk -F, '{print NF}' <<< "${GPUS}")"
        export GPU_IDS="[${GPUS}]"
        if ! command -v gunicorn >/dev/null 2>&1; then
            export CUDA_VISIBLE_DEVICES="${GPUS%%,*}"
        fi
        cd "${SERVER_ROOT}/ocr"
        start_flask_server "${SERVER_ROOT}/ocr" "${PORT}"
        ;;

    unified_reward)
        # MODEL_PATH: UnifiedReward-2.0 Qwen3-VL judge. Runs vLLM when VLLM_VENV is set,
        # otherwise a transformers server. TENSOR_PARALLEL defaults to 4.
        export MODEL_PATH="${MODEL_PATH:?MODEL_PATH must be the HF repo id or local path of the judge model}"
        export PORT="${UNIFIED_REWARD_PORT:-18010}"
        export CUDA_VISIBLE_DEVICES="${GPUS}"
        exec bash "${SERVER_ROOT}/unified_reward/vllm_server.sh"
        ;;

    decode)
        # UNIAR_PATH: UniAR checkpoint with bsq_encoder/, sd3_transformer/ and sd3_pipeline/
        export UNIAR_PATH="${UNIAR_PATH:?UNIAR_PATH must point to the UniAR checkpoint}"
        PORT="${DECODE_PORT:-18000}"
        IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
        for i in "${!GPU_LIST[@]}"; do
            CUDA_VISIBLE_DEVICES="${GPU_LIST[$i]}" python "${SERVER_ROOT}/decode/server.py" \
                --sd3-transformer-path "${UNIAR_PATH}/sd3_transformer" \
                --sd3-path "${UNIAR_PATH}/sd3_pipeline" \
                --image-tokenizer-path "${UNIAR_PATH}/bsq_encoder" \
                --port "$((PORT + i))" \
                --inference-skip-final-layernorm &
        done
        wait
        ;;

    *)
        echo "Unknown server: ${NAME}"
        echo "Supported: hpsv2 | geneval | ocr | unified_reward | decode"
        exit 1
        ;;
esac
