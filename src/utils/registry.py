from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

from src.utils.io import read_json


REQUIRED_COMPLETION_FILES = ["config.yaml", "metrics.json", "predictions.npz"]


def classify_run_dir(path: str | Path) -> str:
    path = Path(path)
    status = read_json(path / "status.json", default={}) or {}
    state = status.get("status")
    if state == "completed" and all((path / f).exists() for f in REQUIRED_COMPLETION_FILES):
        return "completed"
    if state == "failed":
        return "failed"
    if state == "running":
        pid = status.get("pid")
        if pid and Path(f"/proc/{pid}").exists():
            return "running"
        return "stale_running"
    if path.exists() and any(path.iterdir()):
        return "incomplete"
    return "not_started"


def write_registry(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "experiment_group",
        "model_name",
        "seed",
        "output_dir",
        "status",
        "started_at",
        "finished_at",
        "command",
        "gpu_info",
        "metrics_path",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def process_exists(pid: int | None) -> bool:
    return bool(pid) and os.path.exists(f"/proc/{pid}")

