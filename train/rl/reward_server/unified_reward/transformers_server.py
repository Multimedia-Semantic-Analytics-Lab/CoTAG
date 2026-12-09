"""UnifiedReward server using transformers (no vLLM dependency).

Exposes the same OpenAI-compatible API that the vLLM server provides,
so client.py and reward_funcs.py work unchanged.

Usage:
    CUDA_VISIBLE_DEVICES=0 python transformers_server.py \
        --model /path/to/UnifiedReward-2.0-qwen3vl-8b \
        --port 18010
"""

from __future__ import annotations

import argparse
import base64
import io
import time
import traceback
import threading

import torch
from flask import Flask, jsonify, request as flask_request
from PIL import Image

app = Flask(__name__)

_model = None
_processor = None
_model_name = "UnifiedReward"
_lock = threading.Lock()


def load_model(model_path: str, dtype: str = "bfloat16"):
    global _model, _processor
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch_dtype = getattr(torch, dtype)
    print(f"[transformers_server] loading model from {model_path} (dtype={dtype})...")
    t0 = time.time()
    _model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    _model.eval()
    _processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    print(f"[transformers_server] model loaded in {time.time() - t0:.1f}s")


def parse_image_from_data_uri(data_uri: str) -> Image.Image:
    header, data = data_uri.split(",", 1)
    img_bytes = base64.b64decode(data)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def parse_messages_to_qwen_format(messages: list) -> tuple[list[dict], list[Image.Image]]:
    """Convert OpenAI chat format to Qwen3VL processor format.

    Input (from client.py):
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
            {"type": "text", "text": "..."}
        ]}]

    Output (for processor.apply_chat_template):
        [{"role": "user", "content": [
            {"type": "image", "image": <PIL.Image>},
            {"type": "text", "text": "..."}
        ]}]
    """
    qwen_messages = []
    images = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, str):
            qwen_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
        elif isinstance(content, list):
            qwen_content = []
            for block in content:
                if block.get("type") == "text":
                    qwen_content.append({"type": "text", "text": block["text"]})
                elif block.get("type") == "image_url":
                    url = block["image_url"]["url"]
                    img = parse_image_from_data_uri(url)
                    images.append(img)
                    qwen_content.append({"type": "image", "image": img})
            qwen_messages.append({"role": role, "content": qwen_content})

    return qwen_messages, images


@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "object": "list",
        "data": [{"id": _model_name, "object": "model"}],
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    try:
        data = flask_request.get_json()
        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 4096)

        qwen_messages, images = parse_messages_to_qwen_format(messages)

        inputs = _processor.apply_chat_template(
            [qwen_messages],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(_model.device)

        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(_model.dtype)

        input_len = inputs["input_ids"].shape[1]

        with _lock:
            with torch.no_grad():
                output_ids = _model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                )

        generated_ids = output_ids[0, input_len:]
        output_text = _processor.decode(generated_ids, skip_special_tokens=True)

        return jsonify({
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": output_text},
                "finish_reason": "stop",
            }],
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"ERROR: {str(e)}"},
                "finish_reason": "stop",
            }],
        }), 500


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to the model")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--served-model-name", default="UnifiedReward")
    args = parser.parse_args()

    global _model_name
    _model_name = args.served_model_name

    load_model(args.model, args.dtype)
    print(f"[transformers_server] serving on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
