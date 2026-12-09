"""Loss, evaluation and checkpoint helpers for Code RM training."""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import BSQTokenRewardModel


def listnet_loss(
    pred_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    group_sizes: list[int],
    temperature: float = 1.0,
) -> torch.Tensor:
    """ListNet loss: cross-entropy between teacher and model softmax distributions
    over the rollouts of the same prompt.

    Args:
        pred_scores: model scores, shape (total_samples,)
        teacher_scores: teacher rewards, shape (total_samples,)
        group_sizes: list of group sizes, sum = total_samples
        temperature: softmax temperature
    """
    loss = pred_scores.new_tensor(0.0)
    offset = 0
    n_groups = 0
    for size in group_sizes:
        if size < 2:
            offset += size
            continue
        pred_group = pred_scores[offset:offset + size] / temperature
        teacher_group = teacher_scores[offset:offset + size] / temperature
        # Cross-entropy: -sum(P_teacher * log P_model)
        p_teacher = F.softmax(teacher_group, dim=0)
        log_p_model = F.log_softmax(pred_group, dim=0)
        loss = loss - (p_teacher * log_p_model).sum()
        n_groups += 1
        offset += size
    if n_groups > 0:
        loss = loss / n_groups
    return loss


@torch.no_grad()
def evaluate(model: BSQTokenRewardModel, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """MSE and Pearson correlation against the teacher reward on a held-out split."""
    model.eval()
    preds, targets, masks = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            visual_codes=batch["visual_codes"],
            visual_mask=batch["visual_mask"],
        )
        preds.append(output["reward"].float().cpu())
        targets.append(batch["teacher_rewards"][:, 0].float().cpu())
        masks.append(batch["teacher_mask"][:, 0].cpu())

    pred = torch.cat(preds)
    target = torch.cat(targets)
    mask = torch.cat(masks)
    if not mask.any():
        return {"val_mse": float("nan"), "val_pearson": float("nan"), "val_count": 0}
    return {
        "val_mse": F.mse_loss(pred[mask], target[mask]).item(),
        "val_pearson": _pearson(pred[mask], target[mask]),
        "val_count": int(mask.sum().item()),
    }


def save_checkpoint(model: BSQTokenRewardModel, output_dir: str, metrics: dict[str, float]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)


def to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if denom.item() == 0:
        return 0.0
    return (x @ y / denom).item()
