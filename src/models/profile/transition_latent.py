from __future__ import annotations

import torch
import torch.nn as nn


class TransitionLatentEncoder(nn.Module):
    def __init__(self, input_dim: int, static_dim: int, latent_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.latent_dim = latent_dim

        self.trans_mlp = nn.Sequential(
            nn.Linear(input_dim * 2 + (static_dim if static_dim > 0 else 0), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch.get("x")
        x_mask = batch.get("x_mask")
        static = batch.get("static")

        if x is None:
            raise ValueError("x is required for TransitionLatentEncoder")

        B, T, D = x.shape
        device = x.device

        if x_mask is None:
            x_mask = torch.ones_like(x)

        masked_x = x * x_mask

        global_valid = x_mask[..., 0].sum(dim=1).clamp(min=1).long() - 1
        last_idx = global_valid.clamp(max=T - 1)
        last_valid = x[torch.arange(B, device=device), last_idx]

        if static is not None:
            trans_features = [masked_x, last_valid.unsqueeze(1).expand(-1, T, -1), static.unsqueeze(1).expand(-1, T, -1)]
        else:
            trans_features = [masked_x, last_valid.unsqueeze(1).expand(-1, T, -1)]

        trans_input = torch.cat(trans_features, dim=-1)
        trans_latent = self.trans_mlp(trans_input)

        return trans_latent
