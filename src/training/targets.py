from __future__ import annotations

from typing import Any

import torch


def select_prediction_target(batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    if "target" in batch and "target_mask" in batch:
        target = batch["target"]
        target_mask = batch["target_mask"]
        if target.ndim in (1, 2):
            return target, target_mask
        raise RuntimeError(
            "Transition samples must expose 2D target tensors. "
            "Legacy 3D targets are deprecated and must be routed through the explicit legacy dataset path."
        )

    y = batch["y"]
    y_mask = batch["y_mask"]
    if y.ndim != 3:
        return y, y_mask
    if not batch.get("legacy_task", False):
        raise RuntimeError(
            "Legacy 3D target selection is disabled for formal experiments. "
            "Use the transition-based dataset or the explicit legacy flag."
        )
    active = batch.get("active")
    if active is None:
        return y[:, -1], y_mask[:, -1]
    active_flat = active.squeeze(-1) if active.ndim == 3 else active
    valid = active_flat > 0
    rev = torch.flip(valid, dims=[1])
    last_from_end = rev.float().argmax(dim=1)
    last = active_flat.shape[1] - 1 - last_from_end
    empty = ~valid.any(dim=1)
    last = torch.where(empty, torch.full_like(last, active_flat.shape[1] - 1), last)
    row = torch.arange(y.shape[0], device=y.device)
    return y[row, last], y_mask[row, last]
