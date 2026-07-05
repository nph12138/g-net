from __future__ import annotations

import torch
from torch import nn

from src.models.base import BasePredictor
from src.models.backbones.sequence_features import sequence_inputs


class TransformerPredictor(BasePredictor):
    model_name = "transformer"

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        history_length: int,
        hidden_dim: int = 128,
        n_heads: int = 4,
        num_layers: int = 2,
        profile_dim: int = 0,
        use_time_delta: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.profile_dim = profile_dim
        self.use_time_delta = use_time_delta
        self.input_proj = nn.Linear(input_dim * 2 + (1 if use_time_delta else 0), hidden_dim)
        self.pos = nn.Parameter(torch.zeros(1, history_length, hidden_dim))
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(hidden_dim + profile_dim, output_dim)

    def forward(self, batch: dict, profile: torch.Tensor | None = None, return_details: bool = False, use_head: bool = True, return_sequence: bool = False) -> dict:
        x = batch.get("x", batch.get("x_history"))
        mask = batch.get("x_mask")
        if mask is None:
            mask = torch.ones_like(x)
        seq = sequence_inputs(batch, use_time_delta=self.use_time_delta)
        h = self.input_proj(seq) + self.pos[:, : seq.shape[1]]
        pad_mask = mask.sum(dim=-1).eq(0)
        all_padded = pad_mask.all(dim=1)
        if all_padded.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_padded, -1] = False
        encoded = self.encoder(h, src_key_padding_mask=pad_mask)
        if return_sequence:
            return {"pred": encoded, "details": {"padding_mask": pad_mask.detach()} if return_details else {}}
        lengths = (~pad_mask).sum(dim=1).clamp(min=1) - 1
        last = encoded[torch.arange(encoded.shape[0], device=encoded.device), lengths]
        if self.profile_dim:
            if profile is None:
                profile = torch.zeros(last.shape[0], self.profile_dim, device=last.device)
            last = torch.cat([last, profile], dim=-1)
        if use_head:
            pred = self.head(last)
        else:
            pred = last
        return {"pred": pred, "details": {"padding_mask": pad_mask.detach()} if return_details else {}}
