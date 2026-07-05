from __future__ import annotations

import torch

from src.models.base import masked_inputs


def sequence_inputs(batch: dict, *, use_time_delta: bool = False) -> torch.Tensor:
    """Build per-step model inputs from values, masks, and optional time deltas."""

    x = masked_inputs(batch)
    mask = batch.get("x_mask")
    if mask is None:
        mask = torch.ones_like(x)
    parts = [x, mask]
    if use_time_delta:
        time_delta = batch.get("time_delta")
        if time_delta is None:
            time_delta = torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        else:
            time_delta = time_delta.to(device=x.device, dtype=x.dtype)
        if time_delta.dim() == 2:
            time_delta = time_delta.unsqueeze(-1)
        parts.append(time_delta)
    return torch.cat(parts, dim=-1)
