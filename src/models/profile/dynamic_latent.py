from __future__ import annotations

import torch
from torch import nn


class DynamicLatentEncoder(nn.Module):
    def __init__(self, input_dim: int, static_dim: int, latent_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.latent_dim = latent_dim

        self.hist_mlp = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim // 2),
        )

        if static_dim > 0:
            self.static_mlp = nn.Sequential(
                nn.Linear(static_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim // 2),
            )
        else:
            self.static_mlp = None

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch.get("x")
        x_mask = batch.get("x_mask")
        time_delta = batch.get("time_delta")
        static = batch.get("static")

        if x is None:
            raise ValueError("x is required for DynamicLatentEncoder")

        B, T, D = x.shape
        device = x.device

        if x_mask is None:
            x_mask = torch.ones_like(x)

        masked_x = x * x_mask
        valid_mask = (x_mask.sum(dim=1).clamp(min=1) > 0).float()
        hist_mean = masked_x.sum(dim=1) / (x_mask.sum(dim=1).clamp(min=1) + 1e-8)

        global_valid_counts = x_mask[..., 0].sum(dim=1).clamp(min=1).long() - 1
        global_last_idx = global_valid_counts.clamp(max=T - 1)
        hist_last = x[torch.arange(B, device=device), global_last_idx]

        time_points = torch.arange(T, device=device, dtype=torch.float32)
        time_centered = time_points - time_points.float().mean()
        time_var = (time_centered ** 2).sum()
        if time_var < 1e-8:
            slopes = torch.zeros(B, D, device=device)
        else:
            x_centered = masked_x - hist_mean.unsqueeze(1)
            cov = (x_centered * time_centered.unsqueeze(0).unsqueeze(-1)).sum(dim=1)
            slopes = cov / time_var

        hist_features = torch.cat([hist_mean, hist_last, slopes], dim=-1)
        g_latent_hist = self.hist_mlp(hist_features)

        if self.static_mlp is not None and static is not None:
            g_latent_static = self.static_mlp(static)
            g_latent = torch.cat([g_latent_hist, g_latent_static], dim=-1)
        else:
            g_latent = g_latent_hist

        return g_latent
