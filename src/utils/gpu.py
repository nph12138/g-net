from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

from src.utils.io import write_json, write_status


def get_gpu_info() -> dict[str, Any]:
    import torch

    available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "cuda_available": bool(available),
        "device_count": int(torch.cuda.device_count()) if available else 0,
        "device_name": None,
        "current_device": None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if available:
        current = torch.cuda.current_device()
        info["current_device"] = int(current)
        info["device_name"] = torch.cuda.get_device_name(current)
    return info


def print_gpu_info() -> dict[str, Any]:
    info = get_gpu_info()
    for key, value in info.items():
        print(f"{key}: {value}")
    return info


def resolve_device(
    *,
    require_gpu: bool = True,
    allow_cpu: bool = False,
    gpu_id: int | None = None,
    output_dir: str | Path | None = None,
) -> tuple["torch.device", dict[str, Any]]:
    import torch

    if gpu_id is not None:
        torch.cuda.set_device(gpu_id)
    info = get_gpu_info()
    if require_gpu and not allow_cpu and not info["cuda_available"]:
        if output_dir is not None:
            write_json(Path(output_dir) / "environment.json", info)
            write_status(output_dir, "failed", finished_at=None, exit_code=2, error="GPU unavailable and require_gpu=True")
        raise RuntimeError("GPU unavailable while require_gpu=True. Use --allow-cpu only for explicit CPU debugging.")
    if info["cuda_available"]:
        return torch.device("cuda"), info
    return torch.device("cpu"), info

