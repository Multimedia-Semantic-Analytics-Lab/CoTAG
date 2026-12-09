"""Lightweight prompt + BSQ-code reward model (Code RM) for code-space UniAR RL."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

import torch
from torch import nn


DEFAULT_REWARD_NAMES = [
    "unified_reward",
    "hpsv2_reward",
    "geneval_reward",
    "ocr_reward",
]


@dataclass
class BSQTokenRewardConfig:
    vocab_size: int
    code_dim: int
    hidden_size: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    max_text_length: int = 256
    max_visual_tokens: int = 4096
    pad_token_id: int = 0
    reward_names: list[str] = field(default_factory=lambda: DEFAULT_REWARD_NAMES.copy())
    reward_head_weights: dict[str, float] = field(
        default_factory=lambda: {name: 1.0 for name in DEFAULT_REWARD_NAMES}
    )
    # Only "single_stream" is supported; kept because it is stored in config.json.
    architecture: str = "single_stream"
    # Unused legacy fields kept so earlier config.json files can still be parsed.
    bsq_encoder_path: str = ""
    # Sigmoid output constraint
    reward_sigmoid: bool = False
    reward_sigmoid_min: float = 0.10
    reward_sigmoid_max: float = 0.45
    # Deprecated v1 fields kept so old config.json files can still be parsed.
    reward_pref_weight: float = 0.5
    reward_align_weight: float = 0.3
    reward_prior_weight: float = 0.1
    reward_uncertainty_weight: float = 0.2

    @classmethod
    def from_json(cls, path: str) -> "BSQTokenRewardConfig":
        with open(path, "r") as f:
            data = json.load(f)
        if "reward_names" not in data:
            data["reward_names"] = ["reward"]
            data["reward_head_weights"] = {"reward": 1.0}
        elif "reward_head_weights" not in data:
            data["reward_head_weights"] = {name: 1.0 for name in data["reward_names"]}
        return cls(**data)

    def save_json(self, path: str) -> None:
        data = asdict(self)
        for key in (
            "reward_pref_weight",
            "reward_align_weight",
            "reward_prior_weight",
            "reward_uncertainty_weight",
        ):
            data.pop(key, None)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)


class BSQTokenRewardModel(nn.Module):
    """Small transformer reward model over text tokens and generated BSQ bits.

    The visual input is expected to be UniAR rollout codes with shape
    ``(B, image_tokens, num_levels, spatial_merge_unit, bsq_dim)``. The last
    three dimensions are flattened and projected as one visual token.
    """

    def __init__(self, config: BSQTokenRewardConfig):
        super().__init__()
        self.config = config

        self.text_embedding = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.text_pos_embedding = nn.Embedding(config.max_text_length, config.hidden_size)
        self.visual_projection = nn.Linear(config.code_dim, config.hidden_size)
        self.visual_pos_embedding = nn.Embedding(config.max_visual_tokens, config.hidden_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.type_embedding = nn.Embedding(3, config.hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_size * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.final_norm = nn.LayerNorm(config.hidden_size)

        self.reward_heads = nn.ModuleDict(
            {name: nn.Linear(config.hidden_size, 1) for name in config.reward_names}
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @classmethod
    def from_pretrained(cls, path: str, map_location: Optional[str] = None) -> "BSQTokenRewardModel":
        config = BSQTokenRewardConfig.from_json(os.path.join(path, "config.json"))
        model = cls(config)
        state = torch.load(os.path.join(path, "model.pt"), map_location=map_location)
        state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
        if (
            config.reward_names == ["reward"]
            and "pref_head.weight" in state_dict
            and "reward_heads.reward.weight" not in state_dict
        ):
            state_dict = dict(state_dict)
            state_dict["reward_heads.reward.weight"] = state_dict["pref_head.weight"]
            state_dict["reward_heads.reward.bias"] = state_dict["pref_head.bias"]
        model.load_state_dict(state_dict, strict=False)
        return model

    def save_pretrained(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.config.save_json(os.path.join(path, "config.json"))
        torch.save({"model": self.state_dict()}, os.path.join(path, "model.pt"))

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        visual_codes: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        batch_size = input_ids.shape[0]
        device = input_ids.device

        input_ids = input_ids[:, : self.config.max_text_length]
        attention_mask = attention_mask[:, : self.config.max_text_length].bool()
        text_len = input_ids.shape[1]

        visual_codes = self._prepare_visual_codes(visual_codes)
        visual_len = visual_codes.shape[1]
        if visual_len > self.config.max_visual_tokens:
            visual_codes = visual_codes[:, : self.config.max_visual_tokens]
            visual_len = self.config.max_visual_tokens
            if visual_mask is not None:
                visual_mask = visual_mask[:, : self.config.max_visual_tokens]

        if visual_mask is None:
            visual_mask = torch.ones(batch_size, visual_len, dtype=torch.bool, device=device)
        else:
            visual_mask = visual_mask[:, :visual_len].bool()

        text_pos = torch.arange(text_len, device=device).unsqueeze(0)
        text_embeds = self.text_embedding(input_ids) + self.text_pos_embedding(text_pos)
        text_embeds = text_embeds + self.type_embedding(torch.ones_like(input_ids))

        visual_pos = torch.arange(visual_len, device=device).unsqueeze(0)
        visual_embeds = self.visual_projection(visual_codes)
        visual_embeds = visual_embeds + self.visual_pos_embedding(visual_pos)
        visual_embeds = visual_embeds + self.type_embedding(torch.full((batch_size, visual_len), 2, device=device))

        cls = self.cls_token.expand(batch_size, -1, -1)
        cls = cls + self.type_embedding(torch.zeros(batch_size, 1, dtype=torch.long, device=device))

        hidden = torch.cat([cls, text_embeds, visual_embeds], dim=1)
        keep_mask = torch.cat(
            [
                torch.ones(batch_size, 1, dtype=torch.bool, device=device),
                attention_mask,
                visual_mask,
            ],
            dim=1,
        )

        hidden = self.encoder(hidden, src_key_padding_mask=~keep_mask)
        hidden = self.final_norm(hidden)

        cls_hidden = hidden[:, 0]
        outputs = {
            name: head(cls_hidden).squeeze(-1)
            for name, head in self.reward_heads.items()
        }
        outputs["reward"] = self.combine_reward_heads(outputs)
        return outputs

    def combine_reward_heads(
        self,
        outputs: dict[str, torch.Tensor],
        reward_weights: Optional[dict[str, float]] = None,
    ) -> torch.Tensor:
        weights = reward_weights or self.config.reward_head_weights or {}
        reward = None
        for name in self.config.reward_names:
            if name not in outputs:
                continue
            weight = float(weights.get(name, 1.0))
            term = outputs[name] * weight
            reward = term if reward is None else reward + term
        if reward is None:
            first = next(iter(outputs.values()))
            reward = first.new_zeros(first.shape)
        if self.config.reward_sigmoid:
            reward = torch.sigmoid(reward) * (self.config.reward_sigmoid_max - self.config.reward_sigmoid_min) + self.config.reward_sigmoid_min
        return reward

    def _prepare_visual_codes(self, visual_codes: torch.Tensor) -> torch.Tensor:
        if visual_codes.ndim < 3:
            raise ValueError(
                "visual_codes must have shape (batch, visual_tokens, ...code dims...), "
                f"got {tuple(visual_codes.shape)}"
            )
        visual_codes = visual_codes.float()
        visual_codes = visual_codes.reshape(visual_codes.shape[0], visual_codes.shape[1], -1)
        if visual_codes.shape[-1] != self.config.code_dim:
            raise ValueError(
                f"visual code_dim mismatch: checkpoint expects {self.config.code_dim}, "
                f"got {visual_codes.shape[-1]}"
            )
        # UniAR rollout codes are binary indices. Centering keeps the input scale
        # stable while still accepting already-centered data.
        if visual_codes.min() >= 0 and visual_codes.max() <= 1:
            visual_codes = visual_codes.mul(2.0).sub(1.0)
        return visual_codes


def infer_code_dim(visual_codes: torch.Tensor) -> int:
    if visual_codes.ndim < 3:
        raise ValueError(f"visual_codes must include code dimensions, got {tuple(visual_codes.shape)}")
    if visual_codes.ndim == 4:
        # A single sample saved by the rollout logger has shape
        # (visual_tokens, num_levels, spatial_merge_unit, bsq_dim).
        return math.prod(visual_codes.shape[1:])
    return math.prod(visual_codes.shape[2:])


def create_reward_model(config: BSQTokenRewardConfig) -> BSQTokenRewardModel:
    if config.architecture != "single_stream":
        raise ValueError(f"Unsupported architecture: {config.architecture!r}")
    return BSQTokenRewardModel(config)
