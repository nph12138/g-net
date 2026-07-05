from __future__ import annotations

import torch
from torch import nn

from src.models.base import BasePredictor
from src.models.backbones.sequence_features import sequence_inputs


class MLPPredictor(BasePredictor):
    model_name = "mlp"

    def __init__(self, input_dim: int, output_dim: int, history_length: int, hidden_dim: int = 128, profile_dim: int = 0, use_time_delta: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.profile_dim = profile_dim
        self.use_time_delta = use_time_delta
        in_dim = (input_dim * 2 + (1 if use_time_delta else 0)) * history_length + profile_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, batch: dict, profile: torch.Tensor | None = None, return_details: bool = False, use_head: bool = True) -> dict:
        features = sequence_inputs(batch, use_time_delta=self.use_time_delta).flatten(start_dim=1)
        if self.profile_dim:
            if profile is None:
                profile = torch.zeros(features.shape[0], self.profile_dim, device=features.device)
            features = torch.cat([features, profile], dim=-1)
        h = self.encoder(features)
        if use_head:
            pred = self.head(h)
        else:
            pred = h
        return {"pred": pred, "details": {"profile_used": profile is not None} if return_details else {}}
