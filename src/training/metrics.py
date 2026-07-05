from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import ensure_dir


PRIMARY_FEATURES = ["FIB-4", "ALT", "AST", "GGT", "PLT", "BMI", "waistline", "Glu", "TG", "HDL-C", "LDL-C", "TC", "SBP", "DBP", "Crea", "UA"]


def _feature_alias_key(name: str) -> str:
    return name.lower().replace("_test", "").replace("#", "").replace("-", "").replace("_", "")


def _masked_arrays(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None):
    if mask is None:
        mask = np.ones_like(target)
    return pred, target, mask


def compute_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None,
    *,
    feature_names: list[str],
    system_map: dict[str, list[str]],
) -> dict[str, Any]:
    pred, target, mask = _masked_arrays(pred, target, mask)
    err = (pred - target) * mask
    denom = float(mask.sum().clip(min=1.0))
    mse = float((err**2).sum() / denom)
    mae = float(np.abs(err).sum() / denom)
    nrmse = float(np.sqrt(mse) / (np.nanstd(target[mask > 0]) + 1e-8))
    by_feature = {}
    for i, name in enumerate(feature_names):
        m = mask[:, i] > 0
        if not m.any():
            by_feature[name] = {"missing_feature": True}
            continue
        e = pred[m, i] - target[m, i]
        by_feature[name] = {"rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))), "n": int(m.sum())}
    by_system = {}
    lower_to_name = {name.lower(): name for name in feature_names}
    alias_to_name = {_feature_alias_key(name): name for name in feature_names}
    alias_to_name.update(
        {
            "alt": alias_to_name.get("alt"),
            "ast": alias_to_name.get("ast"),
            "ggt": alias_to_name.get("ggt"),
            "plt": alias_to_name.get("plt"),
            "bmi": alias_to_name.get("bmi"),
            "glu": alias_to_name.get("glu"),
            "fastingglucose": alias_to_name.get("glu"),
            "sbp": alias_to_name.get("systolicbloodpressure"),
            "dbp": alias_to_name.get("diastolicbloodpressure"),
        }
    )
    for system, names in system_map.items():
        idx = []
        missing = []
        for name in names:
            resolved = lower_to_name.get(name.lower()) or alias_to_name.get(_feature_alias_key(name))
            if resolved is None:
                missing.append(name)
            else:
                idx.append(feature_names.index(resolved))
        if not idx:
            by_system[system] = {"missing_feature": missing}
            continue
        sys_mask = mask[:, idx]
        sys_err = (pred[:, idx] - target[:, idx]) * sys_mask
        sys_denom = float(sys_mask.sum().clip(min=1.0))
        by_system[system] = {
            "rmse": float(np.sqrt((sys_err**2).sum() / sys_denom)),
            "mae": float(np.abs(sys_err).sum() / sys_denom),
            "missing_feature": missing,
        }
    primary = {}
    for name in PRIMARY_FEATURES:
        resolved = lower_to_name.get(name.lower()) or alias_to_name.get(_feature_alias_key(name))
        primary[name] = by_feature.get(resolved, {"missing_feature": True}) if resolved else {"missing_feature": True}
    return {"overall": {"rmse": float(np.sqrt(mse)), "mae": mae, "nrmse": nrmse}, "by_feature": by_feature, "by_system": by_system, "primary_features": primary}


def compute_primary_rmse(metrics: dict[str, Any]) -> float | None:
    """Extract aggregate RMSE from primary features.

    DEPRECATED: This is a legacy_optional metric. Do NOT use as checkpoint monitor.
    Use compute_macro_rmse_all instead.
    """
    primary = metrics.get("primary_features", {})
    if not primary:
        return None
    valid_rmses = []
    for name, data in primary.items():
        if isinstance(data, dict) and "rmse" in data and not data.get("missing_feature"):
            valid_rmses.append(data["rmse"])
    if not valid_rmses:
        return None
    return float(np.mean(valid_rmses))


def compute_macro_rmse_all(metrics: dict[str, Any]) -> float | None:
    """Compute macro-averaged RMSE across all features.

    Returns the mean of per-feature RMSEs.
    """
    by_feature = metrics.get("by_feature", {})
    if not by_feature:
        return None
    valid_rmses = []
    for name, data in by_feature.items():
        if isinstance(data, dict) and "rmse" in data and not data.get("missing_feature"):
            valid_rmses.append(data["rmse"])
    if not valid_rmses:
        return None
    return float(np.mean(valid_rmses))


def compute_macro_mae_all(metrics: dict[str, Any]) -> float | None:
    """Compute macro-averaged MAE across all features.

    Returns the mean of per-feature MAEs.
    """
    by_feature = metrics.get("by_feature", {})
    if not by_feature:
        return None
    valid_maes = []
    for name, data in by_feature.items():
        if isinstance(data, dict) and "mae" in data and not data.get("missing_feature"):
            valid_maes.append(data["mae"])
    if not valid_maes:
        return None
    return float(np.mean(valid_maes))


def compute_macro_r2_all(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, feature_names: list[str]) -> tuple[float | None, dict[str, float]]:
    """Compute macro-averaged R2 and per-feature R2 across all features.

    Returns:
        Tuple of (macro_r2, per_feature_r2_dict)
    """
    per_feature_r2 = {}
    valid_r2s = []
    for i, name in enumerate(feature_names):
        m = mask[:, i] > 0
        if not m.any():
            per_feature_r2[name] = float("nan")
            continue
        pred_col = pred[m, i]
        target_col = target[m, i]
        target_mean = np.mean(target_col)
        ss_tot = np.sum((target_col - target_mean) ** 2)
        ss_res = np.sum((target_col - pred_col) ** 2)
        if ss_tot < 1e-8:
            per_feature_r2[name] = float("nan")
        else:
            r2 = 1 - ss_res / ss_tot
            per_feature_r2[name] = float(r2)
            valid_r2s.append(float(r2))
    macro_r2 = float(np.mean(valid_r2s)) if valid_r2s else None
    return macro_r2, per_feature_r2


def extract_all_feature_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray | None,
    feature_names: list[str],
) -> dict[str, Any]:
    """Compute all-feature metrics including macro averages.

    Returns a dict with:
    - macro_rmse_all: mean of per-feature RMSEs
    - macro_mae_all: mean of per-feature MAEs
    - macro_r2_all: mean of per-feature R2s
    - per_feature_rmse: {feature_name: rmse}
    - per_feature_mae: {feature_name: mae}
    - per_feature_r2: {feature_name: r2}
    - micro_rmse_all: weighted average RMSE (legacy overall)
    - micro_mae_all: weighted average MAE (legacy overall)
    """
    if mask is None:
        mask = np.ones_like(target)
    pred, target, mask = _masked_arrays(pred, target, mask)

    err = (pred - target) * mask
    micro_denom = float(mask.sum().clip(min=1.0))
    micro_mse = float((err**2).sum() / micro_denom)
    micro_mae = float(np.abs(err).sum() / micro_denom)

    per_feature_rmse = {}
    per_feature_mae = {}
    valid_rmse_vals = []
    valid_mae_vals = []
    for i, name in enumerate(feature_names):
        m = mask[:, i] > 0
        if not m.any():
            per_feature_rmse[name] = float("nan")
            per_feature_mae[name] = float("nan")
            continue
        e = pred[m, i] - target[m, i]
        rmse = float(np.sqrt(np.mean(e**2)))
        mae = float(np.mean(np.abs(e)))
        per_feature_rmse[name] = rmse
        per_feature_mae[name] = mae
        valid_rmse_vals.append(rmse)
        valid_mae_vals.append(mae)

    macro_rmse_all = float(np.mean(valid_rmse_vals)) if valid_rmse_vals else None
    macro_mae_all = float(np.mean(valid_mae_vals)) if valid_mae_vals else None

    macro_r2_all, per_feature_r2 = compute_macro_r2_all(pred, target, mask, feature_names)

    return {
        "macro_rmse_all": macro_rmse_all,
        "macro_mae_all": macro_mae_all,
        "macro_r2_all": macro_r2_all,
        "micro_rmse_all": float(np.sqrt(micro_mse)),
        "micro_mae_all": micro_mae,
        "per_feature_rmse": per_feature_rmse,
        "per_feature_mae": per_feature_mae,
        "per_feature_r2": per_feature_r2,
    }


def write_metric_tables(output_dir: str | Path, metrics: dict[str, Any]) -> None:
    output_dir = ensure_dir(output_dir)
    with (output_dir / "feature_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "rmse", "mae", "n", "missing_feature"])
        for feature, row in metrics["by_feature"].items():
            writer.writerow([feature, row.get("rmse"), row.get("mae"), row.get("n"), row.get("missing_feature", False)])
    with (output_dir / "system_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "rmse", "mae", "missing_feature"])
        for system, row in metrics["by_system"].items():
            writer.writerow([system, row.get("rmse"), row.get("mae"), ";".join(row.get("missing_feature", []))])
