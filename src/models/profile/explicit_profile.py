from __future__ import annotations

import torch
from torch import nn


class ExplicitProfileEncoder(nn.Module):
    def __init__(self, static_dim: int, profile_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.static_dim = static_dim
        self.profile_dim = profile_dim
        if static_dim <= 0 or profile_dim <= 0:
            self.net = None
        else:
            self.net = nn.Sequential(nn.Linear(static_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, profile_dim))

    def forward(self, batch: dict) -> torch.Tensor | None:
        if self.net is None or batch.get("static") is None:
            return None
        static = batch["static"]
        mask = batch.get("static_mask")
        if mask is None:
            mask = torch.ones_like(static)
        return self.net(torch.cat([static * mask, mask], dim=-1))

