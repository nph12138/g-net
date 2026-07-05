from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return torch.mean((pred - target) ** 2)
    denom = mask.sum().clamp(min=1.0)
    return (((pred - target) ** 2) * mask).sum() / denom


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return torch.mean(torch.abs(pred - target))
    denom = mask.sum().clamp(min=1.0)
    return (torch.abs(pred - target) * mask).sum() / denom

