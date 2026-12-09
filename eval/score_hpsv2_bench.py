"""HPSv2 Benchmark: average HPSv2 score per style over generated images.

Usage:
    HPSV2_CKPT=/path/to/HPS_v2.1_compressed.pt CLIP_PATH=/path/to/open_clip_pytorch_model.bin \
        python eval/score_hpsv2_bench.py --run_dir outputs/eval/hpsv2_bench --output_dir outputs/eval/scores

``--run_dir`` is the directory written by scripts/generate_benchmark.sh with
BENCHMARK=hpsv2_bench (<run_dir>/<idx:05d>/samples/0000.png).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "train" / "rl" / "reward_server" / "hpsv2"))
from scorer import HPSv2  # noqa: E402

STYLES = ["anime", "concept-art", "paintings", "photo"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--hpsv2_ckpt", default=None, help="Defaults to HPSV2_CKPT")
    parser.add_argument("--clip_path", default=None, help="Defaults to CLIP_PATH")
    args = parser.parse_args()

    import os
    ckpt = args.hpsv2_ckpt or os.environ.get("HPSV2_CKPT")
    clip = args.clip_path or os.environ.get("CLIP_PATH")
    if not ckpt or not clip:
        raise SystemExit("pass --hpsv2_ckpt/--clip_path or set HPSV2_CKPT/CLIP_PATH")

    from types import SimpleNamespace
    scorer = HPSv2(SimpleNamespace(hps_ckpt_path=ckpt, clip_path=clip))
    scorer.load_to_device("cuda")

    prompts_data = []
    with open(_REPO_ROOT / "eval" / "prompts" / "hpsv2_bench.jsonl") as f:
        for line in f:
            prompts_data.append(json.loads(line))

    scores_by_style = {}
    all_scores = []
    for idx, item in enumerate(prompts_data):
        img_path = Path(args.run_dir) / f"{idx:05d}" / "samples" / "0000.png"
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        with torch.no_grad():
            score = scorer([item.get("instruction") or item["prompt"]], [img])[0]
        scores_by_style.setdefault(item["style"], []).append(float(score))
        all_scores.append(float(score))

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output_dir) / "hpsv2_bench_results.txt"
    lines = ["Style       Mean     Std      N"]
    for style in STYLES:
        if style in scores_by_style:
            scores = scores_by_style[style]
            lines.append(f"{style:<12} {np.mean(scores):.4f}   {np.std(scores):.4f}   {len(scores)}")
    if all_scores:
        lines.append(f"{'Overall':<12} {np.mean(all_scores):.4f}   {np.std(all_scores):.4f}   {len(all_scores)}")
    out_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
