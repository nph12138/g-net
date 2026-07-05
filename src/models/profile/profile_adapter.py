from __future__ import annotations

import json
from pathlib import Path

import torch

from src.data.collate import move_batch_to_device
from src.training.losses import masked_mse
from src.training.targets import select_prediction_target
from src.utils.io import ensure_dir


def adapt_latent_profile(
    model,
    batch: dict,
    *,
    steps: int = 20,
    lr: float = 0.05,
    init_strategy: str = "zero",
    log_path: str | Path | None = None,
) -> torch.Tensor:
    device = next(model.parameters()).device
    batch = move_batch_to_device(batch, device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if not hasattr(model, "latent_profile") or model.latent_profile is None:
        raise RuntimeError("Test-time adaptation requires a model with latent_profile")
    batch_size = batch["x"].shape[0]
    g_latent = model.latent_profile.init_for_batch(batch_size, strategy=init_strategy, device=device).requires_grad_(True)
    optimizer = torch.optim.Adam([g_latent], lr=lr)
    if log_path is not None:
        ensure_dir(Path(log_path).parent)
    for step in range(steps):
        adapt_batch = dict(batch)
        adapt_batch["x"] = batch.get("adapt_x", batch["x"])
        adapt_batch["x_mask"] = torch.ones_like(adapt_batch["x"])
        adapt_batch["y"] = batch.get("adapt_y", batch["y"])
        adapt_batch["y_mask"] = batch.get("adapt_mask", batch["y_mask"])
        optimizer.zero_grad(set_to_none=True)
        out = model(adapt_batch, override_latent=g_latent)
        pred = out["pred"]
        target, mask = select_prediction_target(adapt_batch)
        loss = masked_mse(pred, target, mask)
        loss.backward()
        optimizer.step()
        if log_path is not None:
            with Path(log_path).open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "adaptation_loss": float(loss.detach().cpu())}) + "\n")
    return g_latent.detach()
