from __future__ import annotations

import torch
from torch import nn


class LatentProfileTable(nn.Module):
    def __init__(self, num_patients: int, latent_dim: int):
        super().__init__()
        self.num_patients = num_patients
        self.latent_dim = latent_dim
        self.embedding = nn.Embedding(max(num_patients, 1), latent_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, patient_id: torch.Tensor) -> torch.Tensor:
        patient_id = patient_id.long().clamp(min=0, max=self.num_patients - 1)
        return self.embedding(patient_id)

    def train_mean(self) -> torch.Tensor:
        return self.embedding.weight.detach().mean(dim=0)

    def init_for_batch(self, batch_size: int, *, strategy: str = "zero", device: torch.device | None = None) -> torch.Tensor:
        device = device or self.embedding.weight.device
        if strategy == "train_mean":
            return self.train_mean().to(device).expand(batch_size, -1).clone()
        if strategy == "random_normal":
            return torch.randn(batch_size, self.latent_dim, device=device) * 0.02
        if strategy != "zero":
            raise ValueError(f"Unknown latent init strategy: {strategy}")
        return torch.zeros(batch_size, self.latent_dim, device=device)

