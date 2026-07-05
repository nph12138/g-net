from __future__ import annotations

import torch
from torch import nn

from src.models.base import BasePredictor
from src.models.backbones.sequence_features import sequence_inputs


class GRUPredictor(BasePredictor):
    model_name = "gru"

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, profile_dim: int = 0, use_time_delta: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.profile_dim = profile_dim
        self.use_time_delta = use_time_delta
        self.gru = nn.GRU(input_dim * 2 + (1 if use_time_delta else 0), hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim + profile_dim, output_dim)

    def forward(self, batch: dict, profile: torch.Tensor | None = None, return_details: bool = False, use_head: bool = True, return_sequence: bool = False) -> dict:
        seq = sequence_inputs(batch, use_time_delta=self.use_time_delta)
        out, hidden = self.gru(seq)
        h = hidden[-1]
        if return_sequence:
            return {"pred": out, "details": {"sequence_hidden": out.detach()} if return_details else {}}
        if self.profile_dim:
            if profile is None:
                profile = torch.zeros(h.shape[0], self.profile_dim, device=h.device)
            h = torch.cat([h, profile], dim=-1)
        if use_head:
            pred = self.head(h)
        else:
            pred = h
        return {"pred": pred, "details": {"sequence_hidden": out[:, -1].detach()} if return_details else {}}
