"""OCR scorer — EasyOCR (default) or PaddleOCR based edit-distance reward.

Set ``EASYOCR_MODEL_DIR`` to a directory holding the pre-downloaded EasyOCR
``craft_mlt_25k`` and ``english_g2`` models; downloading is disabled.
PaddleOCR remains available via backend="paddle".
"""

import os
import re

import numpy as np
from PIL import Image
from Levenshtein import distance
from typing import List, Optional, Union


EASYOCR_MODEL_DIR = os.environ.get("EASYOCR_MODEL_DIR")


def _create_easyocr(use_gpu: bool, model_dir: Optional[str] = None):
    from easyocr import Reader

    model_dir = model_dir or EASYOCR_MODEL_DIR
    return Reader(
        ["en"],
        gpu=use_gpu,
        verbose=False,
        download_enabled=False,
        model_storage_directory=model_dir,
    )


def _run_easyocr(reader, img) -> str:
    if isinstance(img, Image.Image):
        img = np.array(img.convert("RGB"))
    texts = reader.readtext(img, detail=0)
    return " ".join(t for t in texts if t)


def _create_paddle_ocr(use_gpu: bool, model_dir: Optional[str]):
    """Create a PaddleOCR instance, handling API differences between 2.x and 3.x."""
    from paddleocr import PaddleOCR
    import paddleocr
    major = int(paddleocr.__version__.split(".")[0])

    if major >= 3:
        kwargs = {"lang": "en", "use_doc_orientation_classify": False,
                  "use_doc_unwarping": False, "use_textline_orientation": False}
        if not use_gpu:
            kwargs["device"] = "cpu"
        return PaddleOCR(**kwargs), "v3"
    else:
        kwargs = {"lang": "en", "use_gpu": use_gpu,
                  "use_angle_cls": False, "show_log": False}
        if model_dir is not None:
            for sub in ["det/en", "rec/en", "cls"]:
                os.makedirs(os.path.join(model_dir, sub), exist_ok=True)
            kwargs["det_model_dir"] = os.path.join(model_dir, "det", "en")
            kwargs["rec_model_dir"] = os.path.join(model_dir, "rec", "en")
            kwargs["cls_model_dir"] = os.path.join(model_dir, "cls")
        return PaddleOCR(**kwargs), "v2"


def _run_ocr(ocr, img, version):
    """Run OCR and return recognized text string."""
    if version == "v3":
        results = list(ocr.predict(img))
        texts = []
        for r in results:
            if isinstance(r, dict) and "rec_texts" in r:
                for txt, score in zip(r["rec_texts"], r["rec_scores"]):
                    if score > 0:
                        texts.append(txt)
        return "".join(texts)
    else:
        result = ocr.ocr(img)
        if result and result[0]:
            return "".join(
                res[1][0] if res[1][1] > 0 else "" for res in result[0]
            )
        return ""


def _best_substring_score(rec: str, tgt: str) -> float:
    """Edit-distance reward of the best-matching window of `rec` against `tgt`.

    Full-string distance is meaningless here: the recognized text contains the
    whole scene (hundreds of chars) while the target is a short quoted phrase,
    so the naive distance saturates to len(tgt) and every reward collapses to 0.
    Windows of *variable* width len(tgt)..len(tgt)+4 are tried: a fixed
    len(tgt)+4 window forces 4 neighbour chars into every comparison, so even
    a perfectly rendered target scores 1 - 4/len(tgt), i.e. 0 for 4-char words.
    """
    if not tgt:
        return 0.0
    best = len(tgt)
    for width in range(len(tgt), len(tgt) + 5):
        for i in range(0, len(rec) - width + 1):
            d = distance(rec[i:i + width], tgt)
            if d < best:
                best = d
                if best == 0:
                    return 1.0
    return 1 - best / len(tgt)


class OcrScorer:
    def __init__(self, use_gpu: bool = True, model_dir: Optional[str] = None,
                 backend: str = "easyocr"):
        self.backend = backend
        if backend == "easyocr":
            self.reader = _create_easyocr(use_gpu, model_dir)
            self.ocr = None
            self.version = None
        else:
            self.ocr, self.version = _create_paddle_ocr(use_gpu, model_dir)
            self.reader = None

    def _recognize(self, img) -> str:
        if self.backend == "easyocr":
            return _run_easyocr(self.reader, img)
        return _run_ocr(self.ocr, img, self.version)

    def __call__(
        self,
        images: Union[List[Image.Image], List[np.ndarray]],
        prompts: List[str],
    ) -> list:
        def extract_quoted_texts(prompt: str) -> str:
            quoted = re.findall(r'''["']([^"']+)["']''', prompt)
            return " ".join(quoted) if quoted else ""

        prompts = [extract_quoted_texts(p) for p in prompts]
        assert len(images) == len(prompts)

        rewards = []
        for img, prompt in zip(images, prompts):
            if not prompt:
                rewards.append(0.0)
                continue
            if isinstance(img, Image.Image):
                # Queued PIL images may be RGBA/P; EasyOCR needs 3-channel.
                # Without this the alpha channel leaks into recognition and
                # some correctly rendered texts score a false 0.
                img = np.array(img.convert("RGB"))
            try:
                recognized = self._recognize(img)
                recognized = recognized.replace(" ", "").lower()
                prompt = prompt.replace(" ", "").lower()
                rewards.append(_best_substring_score(recognized, prompt))
            except Exception as e:
                print(f"OCR processing failed: {e}")
                rewards.append(0.0)
        return rewards


if __name__ == "__main__":
    example_path = os.environ.get("OCR_EXAMPLE_IMAGE", "/path/to/example.png")
    example_image = Image.open(example_path)
    example_prompt = 'New York Skyline with "Hello World" written with fireworks on the sky'
    scorer = OcrScorer(use_gpu=False, model_dir=os.environ.get("OCR_MODEL_DIR"))
    reward = scorer([example_image], [example_prompt])
    print(f"OCR Reward: {reward}")
