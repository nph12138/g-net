from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.utils.io import ensure_dir


def save_checkpoint(path: str | Path, model: torch.nn.Module, extra: dict[str, Any] | None = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {"model_state": model.state_dict(), "extra": extra or {}}
    torch.save(payload, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model_state"])
    return payload.get("extra", {})

