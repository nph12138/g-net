from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_status(
    output_dir: str | Path,
    status: str,
    *,
    started_at: str | None = None,
    finished_at: str | None = None,
    exit_code: int | None = None,
    error: str | None = None,
    completed_markers: dict[str, bool] | None = None,
) -> None:
    output_dir = ensure_dir(output_dir)
    payload = {
        "status": status,
        "started_at": started_at,
        "finished_at": finished_at,
        "exit_code": exit_code,
        "error": error,
        "completed_markers": completed_markers
        or {"config": False, "checkpoint": False, "metrics": False, "predictions": False},
    }
    write_json(output_dir / "status.json", payload)

