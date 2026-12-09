"""Inference wrapper for BSQTokenRewardModel."""

from __future__ import annotations

import os
import json
from typing import Optional

import torch
from transformers import AutoTokenizer

from .model import BSQTokenRewardModel


class TokenRewardScorer:
    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        batch_size: int = 16,
        reward_weights: Optional[dict[str, float]] = None,
    ):
        if not model_path:
            raise ValueError("TokenRewardScorer requires a model_path")

        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or os.environ.get("TOKEN_REWARD_TOKENIZER_PATH") or model_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.reward_weights = reward_weights or _load_reward_weights_from_env()

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = BSQTokenRewardModel.from_pretrained(model_path, map_location="cpu")
        self.model.eval()
        if dtype is not None:
            self.model = self.model.to(dtype=dtype)
        self.model = self.model.to(self.device)

    @torch.no_grad()
    def score(
        self,
        prompts: list[str],
        visual_codes: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        reward_weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        if len(prompts) != visual_codes.shape[0]:
            raise ValueError(f"prompts/codes batch mismatch: {len(prompts)} vs {visual_codes.shape[0]}")

        output_keys = ["reward", *self.model.config.reward_names]
        outputs: dict[str, list[torch.Tensor]] = {key: [] for key in output_keys}
        active_weights = _normalize_reward_weights(reward_weights) or self.reward_weights

        for start in range(0, len(prompts), self.batch_size):
            end = start + self.batch_size
            encoded = self.tokenizer(
                prompts[start:end],
                padding=True,
                truncation=True,
                max_length=self.model.config.max_text_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            codes = visual_codes[start:end].to(self.device)
            mask = visual_mask[start:end].to(self.device) if visual_mask is not None else None
            result = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                visual_codes=codes,
                visual_mask=mask,
            )
            if active_weights is not None:
                result["reward"] = self.model.combine_reward_heads(result, active_weights)
            for key in outputs:
                outputs[key].append(result[key].float().cpu())

        return {key: torch.cat(value, dim=0) for key, value in outputs.items()}


class MultiTokenRewardScorer:
    """Combine multiple single-reward TokenRewardScorer checkpoints."""

    def __init__(
        self,
        model_paths: dict[str, str] | str,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        batch_size: int = 16,
        reward_weights: Optional[dict[str, float]] = None,
    ):
        self.model_paths = _normalize_model_paths(model_paths)
        if not self.model_paths:
            raise ValueError("MultiTokenRewardScorer requires at least one model path")
        self.model_path = json.dumps(self.model_paths, sort_keys=True)
        self.reward_weights = reward_weights or _load_reward_weights_from_env() or {}
        self.scorers = {
            name: TokenRewardScorer(
                model_path=path,
                tokenizer_path=tokenizer_path,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
            )
            for name, path in self.model_paths.items()
        }

    @torch.no_grad()
    def score(
        self,
        prompts: list[str],
        visual_codes: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        reward_weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        active_weights = _normalize_reward_weights(reward_weights) or self.reward_weights
        outputs: dict[str, torch.Tensor] = {}
        final_reward = None

        for name, scorer in self.scorers.items():
            result = scorer.score(prompts, visual_codes, visual_mask=visual_mask)
            if name in result:
                component = result[name]
            else:
                component = result["reward"]
            outputs[name] = component
            weight = float(active_weights.get(name, 1.0))
            term = component * weight
            final_reward = term if final_reward is None else final_reward + term

        if final_reward is None:
            raise ValueError("MultiTokenRewardScorer produced no reward components")
        outputs["reward"] = final_reward
        return outputs


def _load_model_paths_from_env() -> Optional[dict[str, str]]:
    value = os.environ.get("TOKEN_REWARD_MODELS_JSON")
    return _normalize_model_paths(value) if value else None


def _normalize_model_paths(value) -> dict[str, str]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError(f"Expected model paths dict or JSON object, got {type(value)!r}")
    return {str(name): str(path) for name, path in value.items() if path}


def _load_reward_weights_from_env() -> Optional[dict[str, float]]:
    value = os.environ.get("TOKEN_REWARD_WEIGHTS_JSON")
    return _normalize_reward_weights(value)


def _normalize_reward_weights(value) -> Optional[dict[str, float]]:
    if not value:
        return None
    if isinstance(value, dict):
        return value
    return json.loads(value)
