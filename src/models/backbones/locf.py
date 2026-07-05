from __future__ import annotations

import torch

from src.models.base import BasePredictor


class LOCFPredictor(BasePredictor):
    model_name = "locf"

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, batch: dict, profile: torch.Tensor | None = None, return_details: bool = False) -> dict:
        x = batch["x"]
        mask = batch.get("x_mask")
        if mask is None:
            pred = x[:, -1, : self.output_dim]
        else:
            pred = torch.zeros(x.shape[0], self.output_dim, device=x.device, dtype=x.dtype)
            for t in range(x.shape[1]):
                valid = mask[:, t, : self.output_dim] > 0
                pred = torch.where(valid, x[:, t, : self.output_dim], pred)
        return {"pred": pred, "details": {} if not return_details else {"method": "last_observation_carried_forward"}}

