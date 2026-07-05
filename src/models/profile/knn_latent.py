from __future__ import annotations

import torch
import torch.nn as nn


class KNNLatentEncoder(nn.Module):
    def __init__(self, input_dim: int, static_dim: int, latent_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.latent_dim = latent_dim

        self.hist_encoder = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        if static_dim > 0:
            self.static_encoder = nn.Sequential(
                nn.Linear(static_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        else:
            self.static_encoder = None

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch.get("x")
        x_mask = batch.get("x_mask")
        static = batch.get("static")

        if x is None:
            raise ValueError("x is required for KNNLatentEncoder")

        B, T, D = x.shape
        device = x.device

        if x_mask is None:
            x_mask = torch.ones_like(x)

        masked_x = x * x_mask
        feature_counts = x_mask.sum(dim=1).clamp(min=1)
        hist_mean = masked_x.sum(dim=1) / (feature_counts + 1e-8)

        global_valid = x_mask[..., 0].sum(dim=1).clamp(min=1).long() - 1
        last_idx = global_valid.clamp(max=T - 1)
        hist_last = x[torch.arange(B, device=device), last_idx]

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
        g_hist = self.hist_encoder(hist_features)

        if self.static_encoder is not None and static is not None:
            g_static = self.static_encoder(static)
            g_latent = g_hist + g_static
        else:
            g_latent = g_hist

        return g_latent

    def encode_patient_features(self, x: torch.Tensor, x_mask: torch.Tensor | None = None, static: torch.Tensor | None = None) -> torch.Tensor:
        device = x.device
        B, T, D = x.shape
        if x_mask is None:
            x_mask = torch.ones_like(x)
        masked_x = x * x_mask
        feature_counts = x_mask.sum(dim=1).clamp(min=1)
        hist_mean = masked_x.sum(dim=1) / (feature_counts + 1e-8)
        global_valid = x_mask[..., 0].sum(dim=1).clamp(min=1).long() - 1
        last_idx = global_valid.clamp(max=T - 1)
        hist_last = x[torch.arange(B, device=device), last_idx]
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
        g_hist = self.hist_encoder(hist_features)
        if self.static_encoder is not None and static is not None:
            g_static = self.static_encoder(static)
            return g_hist + g_static
        return g_hist
