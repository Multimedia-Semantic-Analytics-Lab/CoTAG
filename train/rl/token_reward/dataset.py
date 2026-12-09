"""Code RM training data.

``manifest.jsonl`` holds one line per policy rollout::

    {"id": "step0_rank0_0",
     "prompt": "a red cube on the left of a blue sphere",
     "visual_codes_path": "codes/step_0/rollout_rank0_0.pt",
     "task": "general",
     "teacher_rewards": {"hpsv2_reward": 0.71}}

Relative ``visual_codes_path`` values are resolved against the manifest's
directory. The ``.pt`` file stores ``{"visual_codes": tensor}`` of shape
``(image_tokens, num_levels, spatial_merge_unit, bsq_dim)``, e.g. ``(256, 4, 4, 64)``
for 512x512 UniAR rollouts. A scalar ``teacher_reward`` is also accepted.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import Dataset

from .model import DEFAULT_REWARD_NAMES


@dataclass
class TokenRewardExample:
    sample_id: str
    prompt: str
    visual_codes_path: str
    teacher_rewards: tuple[float, ...]
    teacher_mask: tuple[bool, ...]
    source: str = "unknown"
    task: str = "general"


def load_manifest(
    manifest_path: str,
    reward_names: Optional[list[str]] = None,
) -> list[TokenRewardExample]:
    """Load rollouts that have at least one teacher label."""

    base_dir = os.path.dirname(os.path.abspath(manifest_path))
    reward_names = reward_names or infer_reward_names(manifest_path)
    examples: list[TokenRewardExample] = []

    with open(manifest_path, "r") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            teacher_rewards, teacher_mask = _teacher_reward_vector(item, reward_names)
            if not any(teacher_mask):
                continue

            codes_path = item["visual_codes_path"]
            if not os.path.isabs(codes_path):
                codes_path = os.path.join(base_dir, codes_path)

            examples.append(TokenRewardExample(
                sample_id=str(item.get("id", line_idx)),
                prompt=item["prompt"],
                visual_codes_path=codes_path,
                teacher_rewards=tuple(float(value) for value in teacher_rewards),
                teacher_mask=tuple(bool(value) for value in teacher_mask),
                source=item.get("source", "unknown"),
                task=item.get("task", "general"),
            ))

    return examples


class TokenRewardDataset(Dataset):
    """One example (prompt, codes, teacher rewards) per item. Used for validation."""

    def __init__(self, manifest_path: str, tokenizer, reward_names: Optional[list[str]] = None):
        self.reward_names = reward_names or infer_reward_names(manifest_path)
        self.examples = load_manifest(manifest_path, reward_names=self.reward_names)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        return {
            "sample_id": example.sample_id,
            "prompt": example.prompt,
            "visual_codes": _load_codes(example.visual_codes_path),
            "teacher_rewards": torch.tensor(example.teacher_rewards, dtype=torch.float32),
            "teacher_mask": torch.tensor(example.teacher_mask, dtype=torch.bool),
            "source": example.source,
            "task": example.task,
        }


class ListwiseTokenRewardDataset(Dataset):
    """Yields all rollouts of one prompt as a single ListNet group."""

    def __init__(
        self,
        manifest_path: str,
        tokenizer,
        reward_names: Optional[list[str]] = None,
        min_group_size: int = 2,
    ):
        self.reward_names = reward_names or infer_reward_names(manifest_path)
        self.examples = load_manifest(manifest_path, reward_names=self.reward_names)
        self.tokenizer = tokenizer

        # Group examples by prompt
        by_prompt: dict[str, list[int]] = defaultdict(list)
        for i, ex in enumerate(self.examples):
            by_prompt[ex.prompt].append(i)
        self.groups = [indices for indices in by_prompt.values() if len(indices) >= min_group_size]

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict:
        items = []
        for idx in self.groups[index]:
            ex = self.examples[idx]
            items.append({
                "prompt": ex.prompt,
                "visual_codes": _load_codes(ex.visual_codes_path),
                "teacher_rewards": torch.tensor(ex.teacher_rewards, dtype=torch.float32),
                "teacher_mask": torch.tensor(ex.teacher_mask, dtype=torch.bool),
            })
        return {"items": items, "prompt": items[0]["prompt"]}


def collate_listwise_batch(batch: list[dict], tokenizer, max_text_length: int) -> dict:
    """Collate listwise groups. Each batch element is one prompt group."""
    all_prompts = []
    all_codes = []
    all_rewards = []
    all_masks = []
    group_sizes = []

    for group in batch:
        items = group["items"]
        group_sizes.append(len(items))
        for item in items:
            all_prompts.append(item["prompt"])
            all_codes.append(item["visual_codes"])
            all_rewards.append(item["teacher_rewards"])
            all_masks.append(item["teacher_mask"])

    encoded = tokenizer(
        all_prompts, padding=True, truncation=True,
        max_length=max_text_length, return_tensors="pt",
    )
    visual_codes, visual_mask = _pad_codes(all_codes)
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "visual_codes": visual_codes,
        "visual_mask": visual_mask,
        "teacher_rewards": torch.stack(all_rewards),
        "teacher_mask": torch.stack(all_masks),
        "group_sizes": group_sizes,
    }


def collate_reward_batch(batch: list[dict], tokenizer, max_text_length: int) -> dict:
    prompts = [item["prompt"] for item in batch]
    encoded = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_text_length,
        return_tensors="pt",
    )
    visual_codes, visual_mask = _pad_codes([item["visual_codes"] for item in batch])
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "visual_codes": visual_codes,
        "visual_mask": visual_mask,
        "teacher_rewards": torch.stack([item["teacher_rewards"] for item in batch]),
        "teacher_mask": torch.stack([item["teacher_mask"] for item in batch]),
    }


def infer_reward_names(manifest_path: str, preferred_names: Optional[list[str]] = None) -> list[str]:
    preferred_names = preferred_names or DEFAULT_REWARD_NAMES
    names = set()
    has_scalar = False
    with open(manifest_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("teacher_reward") is not None:
                has_scalar = True
            for name, value in (item.get("teacher_rewards") or {}).items():
                if value is not None:
                    names.add(name)

    ordered = [name for name in preferred_names if name in names]
    if ordered:
        return ordered
    if names:
        return sorted(names)
    if has_scalar:
        return ["reward"]
    return preferred_names.copy()


def _teacher_reward_vector(item: dict, reward_names: list[str]) -> tuple[list[float], list[bool]]:
    rewards = item.get("teacher_rewards") or {}
    values = []
    mask = []
    for name in reward_names:
        value = rewards.get(name)
        if value is None and name == "reward":
            value = item.get("teacher_reward")
        if value is None:
            values.append(0.0)
            mask.append(False)
        else:
            values.append(float(value))
            mask.append(True)
    return values, mask


def _load_codes(path: str) -> torch.Tensor:
    codes = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(codes, dict):
        for key in ("visual_codes", "completion_ids", "codes", "bsq_codes"):
            if key in codes:
                codes = codes[key]
                break
    if not isinstance(codes, torch.Tensor):
        raise TypeError(f"Expected tensor codes in {path}, got {type(codes)!r}")
    if codes.ndim >= 6 and codes.shape[0] == 1:
        codes = codes.squeeze(0)
    return codes.long()


def _pad_codes(codes_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(codes.shape[0] for codes in codes_list)
    tail_shape = codes_list[0].shape[1:]
    for codes in codes_list:
        if codes.shape[1:] != tail_shape:
            raise ValueError(f"All visual code tensors in a batch must share code shape, got {codes.shape[1:]} vs {tail_shape}")

    padded = torch.zeros((len(codes_list), max_len, *tail_shape), dtype=torch.long)
    mask = torch.zeros((len(codes_list), max_len), dtype=torch.bool)
    for idx, codes in enumerate(codes_list):
        padded[idx, : codes.shape[0]] = codes
        mask[idx, : codes.shape[0]] = True
    return padded, mask
