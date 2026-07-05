#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.masld_dataset import MASLD_SYSTEM_MAP, default_masld_spec
from src.data.mimic_dataset import MIMIC_SYSTEM_MAP
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, utc_now, write_json


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.astype(str).item()
    if isinstance(value, np.ndarray):
        return [_decode(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _dataset_stats(ds: h5py.Dataset) -> dict[str, Any]:
    info: dict[str, Any] = {"shape": list(ds.shape), "dtype": str(ds.dtype)}
    if ds.shape == ():
        info["value"] = _decode(ds[()])
        return info
    if ds.dtype.kind in {"f", "i", "u", "b"}:
        arr = ds[()]
        info["nan_count"] = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        info["inf_count"] = int(np.isinf(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr.reshape(-1)
        if finite.size:
            info["min"] = float(np.min(finite))
            info["max"] = float(np.max(finite))
            info["mean"] = float(np.mean(finite))
    elif ds.dtype.kind in {"O", "S", "U"}:
        values = _decode(ds[()])
        info["sample"] = values[:10] if isinstance(values, list) else values
    return info


def _tree_lines(group: h5py.Group, prefix: str = "") -> list[str]:
    lines: list[str] = []
    for key in sorted(group.keys()):
        obj = group[key]
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(obj, h5py.Group):
            lines.append(f"- `{path}/`")
            lines.extend(_tree_lines(obj, path))
        else:
            lines.append(f"- `{path}`: shape={tuple(obj.shape)}, dtype={obj.dtype}")
    return lines


def _read_names(h5: h5py.File, name: str) -> list[str]:
    path = f"meta/{name}"
    if path not in h5:
        return []
    values = _decode(h5[path][()])
    return [str(v) for v in values]


def _split_summary(h5: h5py.File, split: str) -> dict[str, Any]:
    group = h5[split]
    out: dict[str, Any] = {"keys": sorted(group.keys()), "datasets": {}}
    for key in sorted(group.keys()):
        obj = group[key]
        if isinstance(obj, h5py.Dataset):
            out["datasets"][key] = _dataset_stats(obj)
    if "prev_outputs" in group:
        out["sample_count"] = int(group["prev_outputs"].shape[0])
        out["sequence_length"] = int(group["prev_outputs"].shape[1])
        out["feature_dim"] = int(group["prev_outputs"].shape[2])
    return out


def audit_masld_h5(path: Path) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "dataset": "masld",
        "h5_path": str(path),
        "exists": path.exists(),
        "file_size_bytes": path.stat().st_size if path.exists() else None,
        "generated_at": utc_now(),
    }
    if not path.exists():
        audit["error"] = "H5 file does not exist."
        return audit
    with h5py.File(path, "r") as h5:
        audit["tree"] = _tree_lines(h5)
        audit["meta"] = {
            "feature_names": _read_names(h5, "feature_names"),
            "state_feature_names": _read_names(h5, "state_feature_names"),
            "static_feature_names": _read_names(h5, "static_feature_names"),
            "treatment_feature_names": _read_names(h5, "treatment_feature_names"),
            "continuous_feature_names": _read_names(h5, "continuous_feature_names"),
            "binary_feature_names": _read_names(h5, "binary_feature_names"),
            "state_level": _decode(h5["meta/state_level"][()]) if "meta/state_level" in h5 else None,
            "time_delta_unit": _decode(h5["meta/time_delta_unit"][()]) if "meta/time_delta_unit" in h5 else None,
        }
        audit["splits"] = {split: _split_summary(h5, split) for split in ["train", "val", "test"] if split in h5}
        train = audit["splits"].get("train", {})
        keys = set(train.get("keys", []))
        audit["presence"] = {
            "has_mask": bool({"prev_output_mask", "target_mask", "feature_mask_outputs"} & keys),
            "has_static": "static_features" in keys,
            "has_patient_id": "patient_ids" in keys,
            "has_time_delta": "auxiliary_time_delta" in keys,
            "has_active_entries": "active_entries" in keys,
            "is_transition_format": {"prev_outputs", "outputs"}.issubset(keys),
        }
    audit["mapping"] = {
        "x": "split/prev_outputs",
        "x_mask": "split/prev_output_mask when present; otherwise finite(prev_outputs)",
        "y": "split/outputs",
        "y_mask": "split/target_mask when present; otherwise split/feature_mask_outputs or finite(outputs)",
        "time_delta": "split/auxiliary_time_delta",
        "static": "split/static_features",
        "static_mask": "finite(static_features)",
        "active": "split/active_entries",
        "patient_id": "split/patient_ids for trace metadata; split-local integer index for latent table",
    }
    required = ["prev_outputs", "outputs"]
    train_keys = set(audit.get("splits", {}).get("train", {}).get("keys", []))
    audit["missing_required_fields"] = [key for key in required if key not in train_keys]
    audit["adaptation_plan"] = [
        "Use transition-format state prediction: historical multi-organ state x predicts next multi-organ state y.",
        "Treat treatment fields as non-primary legacy covariates and do not feed them as the main task input.",
        "Use train split only to fit state standardization statistics.",
        "Use masks to exclude missing targets from loss; replace non-finite x/y/static values with zero after mask creation.",
        "Use real H5 by default; allow synthetic only when explicitly requested.",
    ]
    audit["system_groups"] = MASLD_SYSTEM_MAP
    return audit


def audit_mimic_h5(path: Path) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "dataset": "mimic",
        "h5_path": str(path),
        "exists": path.exists(),
        "file_size_bytes": path.stat().st_size if path.exists() else None,
        "generated_at": utc_now(),
    }
    if not path.exists():
        audit["error"] = "H5 file does not exist."
        return audit
    with h5py.File(path, "r") as h5:
        audit["tree"] = _tree_lines(h5)
        feature_names = _read_names(h5, "feature_names")
        static_names = _read_names(h5, "static_names")
        audit["meta"] = {
            "feature_names": feature_names,
            "static_names": static_names,
        }
        audit["splits"] = {split: _split_summary(h5, split) for split in ["train", "val", "test"] if split in h5}
        train = audit["splits"].get("train", {})
        keys = set(train.get("keys", []))
        audit["presence"] = {
            "has_mask": bool({"prev_output_mask", "target_mask", "feature_mask_outputs"} & keys),
            "has_static": "static_features" in keys,
            "has_patient_id": "patient_ids" in keys,
            "has_time_delta": "auxiliary_time_delta" in keys,
            "has_active_entries": "active_entries" in keys,
            "is_transition_format": {"prev_outputs", "outputs"}.issubset(keys),
        }
    audit["mapping"] = {
        "x": "split/prev_outputs",
        "x_mask": "split/prev_output_mask when present; otherwise finite(prev_outputs)",
        "y": "split/outputs",
        "y_mask": "split/target_mask when present; otherwise split/feature_mask_outputs or finite(outputs)",
        "time_delta": "split/auxiliary_time_delta if present",
        "static": "split/static_features",
        "static_mask": "finite(static_features)",
        "active": "split/active_entries",
        "patient_id": "split/patient_ids for trace metadata; split-local integer index for latent table",
    }
    required = ["prev_outputs", "outputs"]
    train_keys = set(audit.get("splits", {}).get("train", {}).get("keys", []))
    audit["missing_required_fields"] = [key for key in required if key not in train_keys]
    audit["adaptation_plan"] = [
        "Use transition-format state prediction: historical clinical state x predicts next clinical state y.",
        "Treat any auxiliary covariates as non-primary features and do not feed them as the main task input unless explicitly ablated.",
        "Use train split only to fit state standardization statistics.",
        "Use masks to exclude missing targets from loss; replace non-finite x/y/static values with zero after mask creation.",
        "Use real H5 by default; allow synthetic only when explicitly requested.",
    ]
    audit["system_groups"] = MIMIC_SYSTEM_MAP
    return audit


def render_markdown(audit: dict[str, Any]) -> str:
    dataset = str(audit.get("dataset", "dataset")).lower()
    lines = [
        f"# {dataset.upper()} H5 Audit",
        "",
        f"Generated at: {audit.get('generated_at')}",
        "",
        "## File",
        "",
        f"- Path: `{audit.get('h5_path')}`",
        f"- Exists: `{audit.get('exists')}`",
        f"- Size bytes: `{audit.get('file_size_bytes')}`",
    ]
    if audit.get("error"):
        lines += ["", "## Error", "", str(audit["error"])]
        return "\n".join(lines) + "\n"
    lines += ["", "## H5 Keys Tree", "", *audit["tree"]]
    meta = audit["meta"]
    lines += ["", "## Feature Metadata", ""]
    if dataset == "masld":
        lines += [
            f"- Feature names source: `meta/feature_names`, count={len(meta['feature_names'])}",
            f"- State feature names source: `meta/state_feature_names`, count={len(meta['state_feature_names'])}",
            f"- Static feature names source: `meta/static_feature_names`, count={len(meta['static_feature_names'])}",
            f"- Treatment feature names source: `meta/treatment_feature_names`, count={len(meta['treatment_feature_names'])}",
            f"- State level: `{meta.get('state_level')}`",
            f"- Time delta unit: `{meta.get('time_delta_unit')}`",
            "",
            "State features:",
            "",
            ", ".join(f"`{name}`" for name in meta["state_feature_names"]),
            "",
            "Static features:",
            "",
            ", ".join(f"`{name}`" for name in meta["static_feature_names"]),
        ]
    else:
        lines += [
            f"- Feature names source: `meta/feature_names`, count={len(meta['feature_names'])}",
            f"- Static feature names source: `meta/static_names`, count={len(meta['static_names'])}",
            "",
            "State features:",
            "",
            ", ".join(f"`{name}`" for name in meta["feature_names"]),
            "",
            "Static features:",
            "",
            ", ".join(f"`{name}`" for name in meta["static_names"]),
        ]
    lines += ["", "## Split Summary", ""]
    for split, summary in audit["splits"].items():
        lines += [
            f"### {split}",
            "",
            f"- Keys: {', '.join(f'`{k}`' for k in summary['keys'])}",
            f"- Samples: `{summary.get('sample_count')}`",
            f"- Sequence length T: `{summary.get('sequence_length')}`",
            f"- Feature dimension D: `{summary.get('feature_dim')}`",
            "",
            "| Dataset | Shape | Dtype | NaN | Inf | Min | Max | Mean |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
        for key, row in summary["datasets"].items():
            lines.append(
                f"| `{key}` | `{row.get('shape')}` | `{row.get('dtype')}` | {row.get('nan_count', '')} | {row.get('inf_count', '')} | {row.get('min', '')} | {row.get('max', '')} | {row.get('mean', '')} |"
            )
        lines.append("")
    presence = audit["presence"]
    lines += [
        "## Required Field Presence",
        "",
        f"- Mask exists: `{presence['has_mask']}`",
        f"- Static exists: `{presence['has_static']}`",
        f"- Patient id exists: `{presence['has_patient_id']}`",
        f"- Time delta exists: `{presence['has_time_delta']}`",
        f"- Active entries exists: `{presence['has_active_entries']}`",
        f"- Transition-format: `{presence['is_transition_format']}`",
        f"- Missing required fields: `{audit['missing_required_fields']}`",
        "",
        "## Unified Batch Mapping",
        "",
    ]
    for key, value in audit["mapping"].items():
        lines.append(f"- `{key}` <- {value}")
    lines += ["", "## Adaptation Plan", ""]
    lines.extend(f"- {item}" for item in audit["adaptation_plan"])
    return "\n".join(lines) + "\n"


def resolve_masld_path(config_path: Path | None) -> Path:
    if config_path is None:
        return ROOT / "data" / "masld" / "datasets.h5"
    config = load_yaml(config_path)
    dataset_cfg = config.get("dataset", config)
    if not isinstance(dataset_cfg, dict):
        dataset_cfg = config
    raw = dataset_cfg.get("path") or dataset_cfg.get("data_path") or "data/masld/datasets.h5"
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def resolve_mimic_path(config_path: Path | None) -> Path:
    if config_path is None:
        return ROOT / "data" / "mimic" / "mimic4_with_comorbidities_masld_format.h5"
    config = load_yaml(config_path)
    dataset_cfg = config.get("dataset", config)
    if not isinstance(dataset_cfg, dict):
        dataset_cfg = config
    raw = dataset_cfg.get("path") or dataset_cfg.get("data_path") or "data/mimic/mimic4_with_comorbidities_masld_format.h5"
    path = Path(raw)
    if path.is_absolute():
        return path
    resolved = ROOT / path
    if resolved.exists():
        return resolved
    if path.parts and path.parts[0] == "data":
        fallback = ROOT / "data" / "processed" / path.name
        if fallback.exists():
            return fallback
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit expected longitudinal dataset interface and local data files.")
    parser.add_argument("--dataset", choices=["masld", "mimic"], default="masld")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.dataset == "masld":
        path = resolve_masld_path(args.config)
        audit = audit_masld_h5(path)
        default_output = ROOT / "docs" / f"masld_h5_audit_{utc_now().replace('-', '').replace(':', '').replace('T', '_').replace('Z', '')}.md"
        output = args.output or default_output
        output = output if output.is_absolute() else ROOT / output
        ensure_dir(output.parent)
        output.write_text(render_markdown(audit), encoding="utf-8")
        write_json(ROOT / "results" / "audit" / "dataset_audit_latest.json", audit)
        print(output)
        return 0 if not audit.get("error") and not audit.get("missing_required_fields") else 1
    path = resolve_mimic_path(args.config)
    audit = audit_mimic_h5(path)
    output = args.output or ROOT / "results" / "audit" / "dataset_audit_latest.json"
    output = output if output.is_absolute() else ROOT / output
    ensure_dir(output.parent)
    output.write_text(render_markdown(audit), encoding="utf-8")
    write_json(ROOT / "results" / "audit" / "dataset_audit_latest.json", audit)
    print(output)
    return 0 if not audit.get("error") and not audit.get("missing_required_fields") else 1


if __name__ == "__main__":
    raise SystemExit(main())
