from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class BasePredictor(nn.Module, ABC):
    model_name = "base"

    @abstractmethod
    def forward(self, batch: dict, profile: torch.Tensor | None = None, return_details: bool = False) -> dict:
        raise NotImplementedError


def masked_inputs(batch: dict) -> torch.Tensor:
    x = batch["x"]
    mask = batch.get("x_mask")
    return x if mask is None else x * mask


def first_horizon(y: torch.Tensor) -> torch.Tensor:
    return y[:, 0] if y.ndim == 3 else y

