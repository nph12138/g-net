from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "association_networks" / "sixth_analysis"
MASLD_PATH = ROOT / "data" / "masld" / "datasets.h5"
MIMIC_PATH = ROOT / "data" / "mimic" / "mimic_masld_like_24h_5step.h5"
RNG_SEED = 20260616
N_BOOT = 1000
MIN_PAIR_N = 30
EDGE_THRESHOLD = 0.10
RIDGE_ALPHA = 1.0
BOOT_MAX_OBS = 5000


FEATURE_MAP = {
    "FIB-4": {"masld": "FIB-4", "mimic": "FIB-4"},
    "AST": {"masld": "AST_test", "mimic": "AST_test"},
    "ALT": {"masld": "ALT_test", "mimic": "ALT_test"},
    "PLT": {"masld": "PLT#_test", "mimic": "PLT#_test"},
    "GGT": {"masld": "GGT_test", "mimic": "GGT_test"},
    "ALP": {"masld": "ALP_test", "mimic": "ALP_test"},
    "TBIL": {"masld": "TBIL_test", "mimic": "TBIL_test"},
    "ALB": {"masld": "ALB_test", "mimic": "ALB_test"},
    "BMI": {"masld": "bmi", "mimic": "bmi"},
    "glucose": {"masld": "Glu_test", "mimic": "Glu_test"},
    "TG": {"masld": "TG_test", "mimic": "TG_test"},
    "HDL-C": {"masld": "HDL-C_test", "mimic": "HDL-C_test"},
    "LDL-C": {"masld": "LDL-C_test", "mimic": "LDL-C_test"},
    "TC": {"masld": "TC_test", "mimic": "TC_test"},
}
CORE_FEATURES = ["AST", "ALT", "ALP", "TBIL", "ALB", "PLT", "FIB-4", "BMI"]
COMMON_FEATURES = ["FIB-4", "AST", "ALT", "PLT", "GGT", "ALP", "TBIL", "ALB", "BMI", "glucose", "TG", "HDL-C", "LDL-C", "TC"]
COUNTERFACTUAL_FEATURES = ["ALT", "AST", "FIB-4", "ALB", "TG", "BMI"]


@dataclass
class TrajectoryData:
    name: str
    features: list[str]
    values: np.ndarray
    mask: np.ndarray
    unit_ids: np.ndarray
    time_values: np.ndarray
    static: np.ndarray
    static_names: list[str]
    train_values: np.ndarray
    train_mask: np.ndarray


def decode(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan, np.nan
    if method == "spearman":
        r, p = stats.spearmanr(x, y)
    elif method == "pearson":
        r, p = stats.pearsonr(x, y)
    else:
        raise ValueError(method)
    return float(r), float(p)


def fast_corr_value(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    if method == "spearman":
        x = stats.rankdata(x)
        y = stats.rankdata(y)
    x = x - np.nanmean(x)
    y = y - np.nanmean(y)
    den = np.sqrt(np.nansum(x * x) * np.nansum(y * y))
    return float(np.nansum(x * y) / den) if den > 0 else np.nan


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    finite = np.isfinite(p)
    if finite.sum() == 0:
        return q
    vals = p[finite]
    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)
    adjusted = ranked * m / (np.arange(m) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    q_finite = np.empty_like(adjusted)
    q_finite[order] = adjusted
    q[finite] = q_finite
    return q


def load_masld() -> TrajectoryData:
    with h5py.File(MASLD_PATH, "r") as h5:
        names = decode(h5["meta/feature_names"][()])
        static_names = decode(h5["meta/static_feature_names"][()])
        idx = [names.index(FEATURE_MAP[f]["masld"]) for f in COMMON_FEATURES]
        values_all = []
        masks_all = []
        units_all = []
        times_all = []
        static_all = []
        train_values = None
        train_mask = None
        for split in ["train", "val", "test"]:
            raw = h5[f"{split}/raw_X"][()][:, :, idx].astype("float64")
            seq = h5[f"{split}/sequence_lengths"][()].astype(int)
            mask = np.zeros_like(raw, dtype=bool)
            for i, length in enumerate(seq):
                mask[i, : int(length), :] = np.isfinite(raw[i, : int(length), :])
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            n, t, _ = raw.shape
            values_all.append(raw)
            masks_all.append(mask)
            units_all.append(np.array([f"{split}_{i}" for i in range(n)], dtype=object))
            if f"{split}/dates" in h5:
                times_all.append(h5[f"{split}/dates"][()][:, :t].astype("float64"))
            else:
                times_all.append(np.tile(np.arange(t, dtype=float), (n, 1)))
            static_all.append(h5[f"{split}/static_features"][()].astype("float64"))
            if split == "train":
                train_values = raw
                train_mask = mask
    return TrajectoryData(
        name="MASLD",
        features=COMMON_FEATURES,
        values=np.concatenate(values_all, axis=0),
        mask=np.concatenate(masks_all, axis=0),
        unit_ids=np.concatenate(units_all, axis=0),
        time_values=np.concatenate(times_all, axis=0),
        static=np.concatenate(static_all, axis=0),
        static_names=static_names,
        train_values=train_values,
        train_mask=train_mask,
    )


def load_mimic() -> TrajectoryData:
    with h5py.File(MIMIC_PATH, "r") as h5:
        names = decode(h5["meta/feature_names"][()])
        static_names = decode(h5["meta/static_feature_names"][()])
        idx = [names.index(FEATURE_MAP[f]["mimic"]) for f in COMMON_FEATURES]
        values_all = []
        masks_all = []
        units_all = []
        times_all = []
        static_all = []
        train_values = None
        train_mask = None
        for split in ["train", "val", "test"]:
            raw = h5[f"{split}/outputs"][()][:, :, idx].astype("float64")
            mask = h5[f"{split}/feature_mask_outputs"][()][:, :, idx].astype(bool)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            n = raw.shape[0]
            values_all.append(raw)
            masks_all.append(mask)
            units_all.append(h5[f"{split}/hadm_ids"][()].astype(str).astype(object))
            if f"{split}/dates" in h5:
                times_all.append(h5[f"{split}/dates"][()].astype("float64"))
            else:
                times_all.append(np.tile(np.arange(raw.shape[1], dtype=float), (n, 1)))
            static_all.append(h5[f"{split}/static_features"][()].astype("float64"))
            if split == "train":
                train_values = raw
                train_mask = mask
    return TrajectoryData(
        name="MIMIC",
        features=COMMON_FEATURES,
        values=np.concatenate(values_all, axis=0),
        mask=np.concatenate(masks_all, axis=0),
        unit_ids=np.concatenate(units_all, axis=0),
        time_values=np.concatenate(times_all, axis=0),
        static=np.concatenate(static_all, axis=0),
        static_names=static_names,
        train_values=train_values,
        train_mask=train_mask,
    )


def train_mean_std(data: TrajectoryData) -> tuple[np.ndarray, np.ndarray]:
    d = len(data.features)
    means = np.zeros(d, dtype=float)
    stds = np.ones(d, dtype=float)
    for j in range(d):
        vals = data.train_values[:, :, j][data.train_mask[:, :, j]]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            means[j] = float(np.mean(vals))
            s = float(np.std(vals))
            stds[j] = s if s > 1e-8 else 1.0
    return means, stds


def standardized_values(data: TrajectoryData) -> np.ndarray:
    means, stds = train_mean_std(data)
    return (data.values - means.reshape(1, 1, -1)) / stds.reshape(1, 1, -1)


def flatten_same_time(data: TrajectoryData, use_standardized: bool = True):
    vals = standardized_values(data) if use_standardized else data.values.copy()
    records = []
    for i in range(vals.shape[0]):
        for t in range(vals.shape[1]):
            if data.mask[i, t, :].any():
                records.append((i, t, vals[i, t], data.mask[i, t].copy()))
    return records


def compute_same_time_edges(data: TrajectoryData, method: str = "spearman", n_boot: int = N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RNG_SEED + (0 if data.name == "MASLD" else 100) + (0 if method == "spearman" else 20))
    vals = standardized_values(data)
    rows = []
    d = len(data.features)
    for a in range(d):
        for b in range(a + 1, d):
            pair_mask = data.mask[:, :, a] & data.mask[:, :, b]
            x = vals[:, :, a][pair_mask]
            y = vals[:, :, b][pair_mask]
            unit_has = pair_mask.any(axis=1)
            unit_indices = np.where(unit_has)[0]
            effect, p = safe_corr(x, y, method)
            boots = []
            if n_boot > 0 and len(unit_indices) > 1 and len(x) >= MIN_PAIR_N:
                for _ in range(n_boot):
                    sampled = rng.choice(unit_indices, size=len(unit_indices), replace=True)
                    sm = pair_mask[sampled]
                    bx = vals[sampled, :, a][sm]
                    by = vals[sampled, :, b][sm]
                    if len(bx) > BOOT_MAX_OBS:
                        keep = rng.choice(len(bx), size=BOOT_MAX_OBS, replace=False)
                        bx = bx[keep]
                        by = by[keep]
                    br = fast_corr_value(bx, by, method)
                    if np.isfinite(br):
                        boots.append(br)
            ci_low, ci_high = bootstrap_ci(boots)
            rows.append(
                {
                    "dataset": data.name,
                    "network": f"same_time_{method}",
                    "feature_i": data.features[a],
                    "feature_j": data.features[b],
                    "effect": effect,
                    "p_value": p,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "paired_observations": int(pair_mask.sum()),
                    "paired_units": int(unit_has.sum()),
                }
            )
    df = pd.DataFrame(rows)
    df["q_value"] = bh_fdr(df["p_value"].to_numpy())
    mat = edge_df_to_symmetric_matrix(df, data.features, "effect")
    return df, mat


def bootstrap_ci(values: list[float]) -> tuple[float, float]:
    if not values:
        return np.nan, np.nan
    arr = np.asarray(values, dtype=float)
    return float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))


def edge_df_to_symmetric_matrix(df: pd.DataFrame, features: list[str], column: str) -> pd.DataFrame:
    mat = pd.DataFrame(np.eye(len(features)), index=features, columns=features, dtype=float)
    for row in df.itertuples(index=False):
        mat.loc[row.feature_i, row.feature_j] = getattr(row, column)
        mat.loc[row.feature_j, row.feature_i] = getattr(row, column)
    return mat


def residualize(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    valid = np.isfinite(y) & np.isfinite(cov).all(axis=1)
    out = np.full_like(y, np.nan, dtype=float)
    if valid.sum() < cov.shape[1] + 3:
        return out
    x = np.column_stack([np.ones(valid.sum()), cov[valid]])
    beta = np.linalg.lstsq(x, y[valid], rcond=None)[0]
    out[valid] = y[valid] - x @ beta
    return out


def compute_partial_corr_edges(data: TrajectoryData, n_boot: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    vals = standardized_values(data)
    d = len(data.features)
    rows = []
    age_idx = data.static_names.index("baseline_age") if "baseline_age" in data.static_names else None
    gender_idx = data.static_names.index("gender") if "gender" in data.static_names else None
    bmi_idx = data.features.index("BMI")
    static_age = data.static[:, age_idx] if age_idx is not None else np.zeros(data.values.shape[0])
    static_gender = data.static[:, gender_idx] if gender_idx is not None else np.zeros(data.values.shape[0])
    for a in range(d):
        for b in range(a + 1, d):
            pair_mask = data.mask[:, :, a] & data.mask[:, :, b]
            if pair_mask.sum() < MIN_PAIR_N:
                rows.append(empty_edge(data.name, "same_time_partial", data.features[a], data.features[b], int(pair_mask.sum()), int(pair_mask.any(axis=1).sum())))
                continue
            x = vals[:, :, a][pair_mask]
            y = vals[:, :, b][pair_mask]
            unit_idx, time_idx = np.where(pair_mask)
            covs = [static_age[unit_idx], static_gender[unit_idx]]
            if a != bmi_idx and b != bmi_idx:
                covs.append(vals[:, :, bmi_idx][pair_mask])
            cov = np.column_stack(covs)
            xr = residualize(x, cov)
            yr = residualize(y, cov)
            valid = np.isfinite(xr) & np.isfinite(yr)
            r, p = safe_corr(xr[valid], yr[valid], "pearson")
            rows.append(
                {
                    "dataset": data.name,
                    "network": "same_time_partial",
                    "feature_i": data.features[a],
                    "feature_j": data.features[b],
                    "effect": r,
                    "p_value": p,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "paired_observations": int(valid.sum()),
                    "paired_units": int(np.unique(unit_idx[valid]).size) if valid.size else 0,
                }
            )
    df = pd.DataFrame(rows)
    df["q_value"] = bh_fdr(df["p_value"].to_numpy())
    return df, edge_df_to_symmetric_matrix(df, data.features, "effect")


def empty_edge(dataset: str, network: str, fi: str, fj: str, n: int, units: int) -> dict:
    return {
        "dataset": dataset,
        "network": network,
        "feature_i": fi,
        "feature_j": fj,
        "effect": np.nan,
        "p_value": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "paired_observations": n,
        "paired_units": units,
    }


def transition_table(data: TrajectoryData) -> pd.DataFrame:
    vals = standardized_values(data)
    rows = []
    age_idx = data.static_names.index("baseline_age") if "baseline_age" in data.static_names else None
    gender_idx = data.static_names.index("gender") if "gender" in data.static_names else None
    for unit in range(vals.shape[0]):
        active = data.mask[unit].any(axis=1)
        valid_ts = np.where(active)[0]
        if len(valid_ts) < 2:
            continue
        baseline = vals[unit, valid_ts[0]].copy()
        for prev_t, next_t in zip(valid_ts[:-1], valid_ts[1:]):
            dt = float(data.time_values[unit, next_t] - data.time_values[unit, prev_t])
            row = {
                "unit": unit,
                "prev_t": int(prev_t),
                "next_t": int(next_t),
                "time_delta": dt if np.isfinite(dt) else np.nan,
                "age": data.static[unit, age_idx] if age_idx is not None else np.nan,
                "sex": data.static[unit, gender_idx] if gender_idx is not None else np.nan,
            }
            for k, feature in enumerate(data.features):
                row[f"x_{feature}"] = vals[unit, prev_t, k] if data.mask[unit, prev_t, k] else np.nan
                row[f"y_{feature}"] = vals[unit, next_t, k] if data.mask[unit, next_t, k] else np.nan
                row[f"base_{feature}"] = baseline[k] if data.mask[unit, valid_ts[0], k] else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def ridge_source_beta(y: np.ndarray, source: np.ndarray, cov: np.ndarray, alpha: float = RIDGE_ALPHA) -> tuple[float, float]:
    valid = np.isfinite(y) & np.isfinite(source) & np.isfinite(cov).all(axis=1)
    if valid.sum() < max(MIN_PAIR_N, cov.shape[1] + 5):
        return np.nan, np.nan
    yv = y[valid]
    xv = np.column_stack([np.ones(valid.sum()), source[valid], cov[valid]])
    scale = xv[:, 1:].std(axis=0)
    scale[scale < 1e-8] = 1.0
    xv[:, 1:] = xv[:, 1:] / scale
    penalty = np.eye(xv.shape[1]) * alpha
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xv.T @ xv + penalty, xv.T @ yv)
    pred = xv @ beta
    resid = yv - pred
    dof = max(valid.sum() - xv.shape[1], 1)
    sigma2 = float((resid @ resid) / dof)
    cov_beta = sigma2 * np.linalg.pinv(xv.T @ xv + penalty)
    se = math.sqrt(max(float(cov_beta[1, 1]), 1e-12))
    z = float(beta[1] / se)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(beta[1] / scale[0]), float(p)


def ridge_source_beta_from_valid(y: np.ndarray, source: np.ndarray, cov: np.ndarray, indices: np.ndarray, alpha: float = RIDGE_ALPHA) -> float:
    if len(indices) < max(MIN_PAIR_N, cov.shape[1] + 5):
        return np.nan
    yv = y[indices]
    xv = np.column_stack([np.ones(len(indices)), source[indices], cov[indices]])
    finite = np.isfinite(yv) & np.isfinite(xv).all(axis=1)
    if finite.sum() < max(MIN_PAIR_N, cov.shape[1] + 5):
        return np.nan
    yv = yv[finite]
    xv = xv[finite]
    scale = xv[:, 1:].std(axis=0)
    scale[scale < 1e-8] = 1.0
    xv[:, 1:] = xv[:, 1:] / scale
    penalty = np.eye(xv.shape[1]) * alpha
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xv.T @ xv + penalty, xv.T @ yv)
    return float(beta[1] / scale[0])


def compute_lagged_edges(data: TrajectoryData, n_boot: int = N_BOOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RNG_SEED + (200 if data.name == "MASLD" else 300))
    trans = transition_table(data)
    rows = []
    d = len(data.features)
    bmi = data.features.index("BMI")
    for source_idx, source in enumerate(data.features):
        for target_idx, target in enumerate(data.features):
            y = trans[f"y_{target}"].to_numpy(float)
            x = trans[f"x_{source}"].to_numpy(float)
            cov_cols = [
                trans["age"].to_numpy(float),
                trans["sex"].to_numpy(float),
                trans[f"base_{target}"].to_numpy(float),
                trans["time_delta"].to_numpy(float),
            ]
            if source_idx != bmi and target_idx != bmi:
                cov_cols.append(trans["x_BMI"].to_numpy(float))
            cov = np.column_stack(cov_cols)
            effect, p = ridge_source_beta(y, x, cov)
            valid = np.isfinite(y) & np.isfinite(x) & np.isfinite(cov).all(axis=1)
            valid_units = trans.loc[valid, "unit"].unique()
            unit_to_rows = {
                unit: np.where(valid & (trans["unit"].to_numpy() == unit))[0]
                for unit in valid_units
            }
            boots = []
            if len(valid_units) > 1 and valid.sum() >= MIN_PAIR_N:
                for _ in range(n_boot):
                    sampled_units = rng.choice(valid_units, size=len(valid_units), replace=True)
                    row_idx = np.concatenate([unit_to_rows[u] for u in sampled_units if len(unit_to_rows[u])])
                    if len(row_idx) > BOOT_MAX_OBS:
                        row_idx = rng.choice(row_idx, size=BOOT_MAX_OBS, replace=False)
                    beff = ridge_source_beta_from_valid(y, x, cov, row_idx)
                    if np.isfinite(beff):
                        boots.append(beff)
            ci_low, ci_high = bootstrap_ci(boots)
            rows.append(
                {
                    "dataset": data.name,
                    "network": "lagged_directed_ridge",
                    "feature_i": source,
                    "feature_j": target,
                    "effect": effect,
                    "p_value": p,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "paired_observations": int(valid.sum()),
                    "paired_units": int(len(valid_units)),
                }
            )
    df = pd.DataFrame(rows)
    df["q_value"] = bh_fdr(df["p_value"].to_numpy())
    mat = df.pivot(index="feature_i", columns="feature_j", values="effect").loc[data.features, data.features]
    return df, mat


def counterfactual_matrix(lagged_matrix: pd.DataFrame) -> pd.DataFrame:
    cf = lagged_matrix.copy()
    if "ALB" in cf.index:
        cf.loc["ALB"] = -1.0 * cf.loc["ALB"]
    return cf


def classify_edges(masld: pd.DataFrame, mimic: pd.DataFrame, network: str) -> pd.DataFrame:
    m1 = masld[masld["network"] == network].copy()
    m2 = mimic[mimic["network"] == network].copy()
    merged = m1.merge(m2, on=["feature_i", "feature_j"], suffixes=("_masld", "_mimic"))
    classes = []
    for row in merged.itertuples(index=False):
        em = row.effect_masld
        ei = row.effect_mimic
        sm = np.isfinite(row.q_value_masld) and row.q_value_masld < 0.05 and np.isfinite(em) and abs(em) >= EDGE_THRESHOLD
        si = np.isfinite(row.q_value_mimic) and row.q_value_mimic < 0.05 and np.isfinite(ei) and abs(ei) >= EDGE_THRESHOLD
        if sm and si and np.sign(em) == np.sign(ei):
            label = "conserved"
        elif sm and si and np.sign(em) != np.sign(ei):
            label = "reversed"
        elif sm and (not si or abs(em) >= abs(ei) + EDGE_THRESHOLD):
            label = "MASLD-specific"
        elif si and (not sm or abs(ei) >= abs(em) + EDGE_THRESHOLD):
            label = "MIMIC-specific"
        else:
            label = "not_significant_or_weak"
        classes.append(label)
    merged["edge_class"] = classes
    merged["abs_difference"] = (merged["effect_masld"] - merged["effect_mimic"]).abs()
    return merged.sort_values(["edge_class", "abs_difference"], ascending=[True, False])


def graph_similarity(mat_a: pd.DataFrame, mat_b: pd.DataFrame, network: str) -> dict:
    common = [f for f in mat_a.index if f in mat_b.index]
    a = mat_a.loc[common, common].to_numpy(float)
    b = mat_b.loc[common, common].to_numpy(float)
    if network.startswith("same_time"):
        tri = np.triu_indices_from(a, k=1)
        av = a[tri]
        bv = b[tri]
    else:
        mask = ~np.eye(len(common), dtype=bool)
        av = a[mask]
        bv = b[mask]
    valid = np.isfinite(av) & np.isfinite(bv)
    av = av[valid]
    bv = bv[valid]
    cosine = float(np.dot(av, bv) / (np.linalg.norm(av) * np.linalg.norm(bv))) if len(av) and np.linalg.norm(av) and np.linalg.norm(bv) else np.nan
    pearson = float(stats.pearsonr(av, bv)[0]) if len(av) > 2 and np.std(av) and np.std(bv) else np.nan
    fro = float(np.linalg.norm(av - bv)) if len(av) else np.nan
    spectral = spectral_distance(a, b)
    out = {
        "network": network,
        "n_edges_compared": int(len(av)),
        "cosine_similarity": cosine,
        "pearson_edge_weight_correlation": pearson,
        "frobenius_edge_distance": fro,
        "spectral_distance": spectral,
    }
    for frac in [0.10, 0.20]:
        out[f"top_{int(frac*100)}pct_edge_overlap"] = topk_overlap(av, bv, frac)
    return out


def spectral_distance(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.nan_to_num(a, nan=0.0)
    bb = np.nan_to_num(b, nan=0.0)
    aa = (aa + aa.T) / 2 if aa.shape == aa.T.shape else aa
    bb = (bb + bb.T) / 2 if bb.shape == bb.T.shape else bb
    ev_a = np.linalg.eigvals(aa)
    ev_b = np.linalg.eigvals(bb)
    return float(np.linalg.norm(np.sort(np.real(ev_a)) - np.sort(np.real(ev_b))))


def topk_overlap(a: np.ndarray, b: np.ndarray, frac: float) -> float:
    if len(a) == 0:
        return np.nan
    k = max(1, int(math.ceil(len(a) * frac)))
    ia = set(np.argsort(np.abs(a))[-k:])
    ib = set(np.argsort(np.abs(b))[-k:])
    return float(len(ia & ib) / k)


def save_matrix(mat: pd.DataFrame, name: str) -> None:
    mat.to_csv(OUT_DIR / f"{name}.csv")


def plot_heatmap(mat: pd.DataFrame, title: str, path: Path, cmap: str = "coolwarm") -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    arr = mat.to_numpy(float)
    vmax = np.nanmax(np.abs(arr)) if np.isfinite(arr).any() else 1
    vmax = vmax if vmax > 0 else 1
    im = ax.imshow(arr, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="standardized effect")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def plot_network(edge_df: pd.DataFrame, title: str, path: Path, top_n: int = 30) -> None:
    df = edge_df.copy()
    effect_col = "effect"
    if effect_col not in df.columns and "effect_masld" in df.columns and "effect_mimic" in df.columns:
        df["effect"] = (df["effect_masld"] + df["effect_mimic"]) / 2.0
    df = df[np.isfinite(df["effect"])].copy()
    df = df.sort_values("effect", key=lambda s: s.abs(), ascending=False).head(top_n)
    features = sorted(set(df["feature_i"]) | set(df["feature_j"]))
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False)
    pos = {f: (np.cos(a), np.sin(a)) for f, a in zip(features, angles)}
    fig, ax = plt.subplots(figsize=(7, 7))
    for row in df.itertuples(index=False):
        x1, y1 = pos[row.feature_i]
        x2, y2 = pos[row.feature_j]
        color = "#B03A2E" if row.effect > 0 else "#2E6FB0"
        width = 0.8 + 4 * min(abs(row.effect), 1.0)
        ax.plot([x1, x2], [y1, y2], color=color, alpha=0.45, linewidth=width)
    for f, (x, y) in pos.items():
        ax.scatter([x], [y], s=800, color="#F7F1E3", edgecolor="#333333", zorder=3)
        ax.text(x, y, f, ha="center", va="center", fontsize=9, zorder=4)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def write_summary_doc(static_classes: pd.DataFrame, lag_classes: pd.DataFrame, similarities: pd.DataFrame, audit: dict) -> None:
    conserved = static_classes[static_classes["edge_class"] == "conserved"].copy()
    masld_specific = static_classes[static_classes["edge_class"] == "MASLD-specific"].copy()
    mimic_specific = static_classes[static_classes["edge_class"] == "MIMIC-specific"].copy()
    top_conserved = conserved.sort_values("effect_masld", key=lambda s: s.abs(), ascending=False).head(10)
    text = [
        "# Sixth: Association Network Analysis",
        "",
        "## Status",
        "",
        "Completed.",
        "",
        "## Outputs",
        "",
        "```text",
        str(OUT_DIR),
        "```",
        "",
        "## Main Static Association Findings",
        "",
        f"Conserved same-time Spearman edges: {len(conserved)}",
        f"MASLD-specific same-time edges: {len(masld_specific)}",
        f"MIMIC-specific same-time edges: {len(mimic_specific)}",
        "",
        "Top conserved static edges:",
        "",
        top_conserved[["feature_i", "feature_j", "effect_masld", "effect_mimic", "q_value_masld", "q_value_mimic"]].to_markdown(index=False),
        "",
        "## Graph Similarity",
        "",
        similarities.to_markdown(index=False),
        "",
        "## Completion Audit",
        "",
        "```json",
        json.dumps(audit, indent=2),
        "```",
        "",
        "## Interpretation",
        "",
        "Same-time networks are estimated using Spearman correlations with patient/admission-level bootstrap confidence intervals and FDR correction. Directed lagged networks are standardized one-step predictive associations, not causal effects. Counterfactual response matrices report the expected standardized next-state response to a one-standard-deviation perturbation under the fitted lagged predictive model.",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    masld = load_masld()
    mimic = load_mimic()

    all_edge_tables = []
    matrix_registry = {}
    for data in [masld, mimic]:
        print(f"[sixth] Computing {data.name} same-time Spearman network with {N_BOOT} bootstraps")
        spearman_edges, spearman_mat = compute_same_time_edges(data, "spearman")
        print(f"[sixth] Computing {data.name} Pearson supplement")
        pearson_edges, pearson_mat = compute_same_time_edges(data, "pearson", n_boot=0)
        print(f"[sixth] Computing {data.name} partial-correlation supplement")
        partial_edges, partial_mat = compute_partial_corr_edges(data)
        print(f"[sixth] Computing {data.name} lagged directed network with {N_BOOT} bootstraps")
        lag_edges, lag_mat = compute_lagged_edges(data)
        cf_mat = counterfactual_matrix(lag_mat)

        prefix = data.name.lower()
        for name, mat in [
            (f"{prefix}_same_time_spearman_corr_matrix", spearman_mat),
            (f"{prefix}_same_time_pearson_corr_matrix", pearson_mat),
            (f"{prefix}_same_time_partial_corr_matrix", partial_mat),
            (f"{prefix}_lagged_influence_matrix", lag_mat),
            (f"{prefix}_counterfactual_response_matrix", cf_mat),
        ]:
            save_matrix(mat, name)
            matrix_registry[name] = mat

        all_edge_tables.extend([spearman_edges, pearson_edges, partial_edges, lag_edges])
        plot_heatmap(spearman_mat, f"{data.name} same-time Spearman network", OUT_DIR / f"figure5_{prefix}_static_spearman_heatmap")
        plot_heatmap(lag_mat, f"{data.name} lagged predictive influence", OUT_DIR / f"figure6_{prefix}_lagged_influence_heatmap")
        plot_heatmap(cf_mat, f"{data.name} counterfactual response", OUT_DIR / f"figure6_{prefix}_counterfactual_response_heatmap")
        plot_network(spearman_edges[spearman_edges["q_value"] < 0.05], f"{data.name} static association network", OUT_DIR / f"figure5_{prefix}_static_network")

    all_edges = pd.concat(all_edge_tables, ignore_index=True)
    all_edges.to_csv(OUT_DIR / "all_edge_statistics_with_bootstrap_fdr.csv", index=False)

    static_classes = classify_edges(
        all_edges[(all_edges["dataset"] == "MASLD")],
        all_edges[(all_edges["dataset"] == "MIMIC")],
        "same_time_spearman",
    )
    lag_classes = classify_edges(
        all_edges[(all_edges["dataset"] == "MASLD")],
        all_edges[(all_edges["dataset"] == "MIMIC")],
        "lagged_directed_ridge",
    )
    static_classes.to_csv(OUT_DIR / "shared_specific_reversed_static_edges.csv", index=False)
    lag_classes.to_csv(OUT_DIR / "shared_specific_reversed_lagged_edges.csv", index=False)

    similarities = pd.DataFrame(
        [
            graph_similarity(matrix_registry["masld_same_time_spearman_corr_matrix"], matrix_registry["mimic_same_time_spearman_corr_matrix"], "same_time_spearman"),
            graph_similarity(matrix_registry["masld_lagged_influence_matrix"], matrix_registry["mimic_lagged_influence_matrix"], "lagged_directed_ridge"),
            graph_similarity(matrix_registry["masld_counterfactual_response_matrix"], matrix_registry["mimic_counterfactual_response_matrix"], "counterfactual_response"),
        ]
    )
    similarities.to_csv(OUT_DIR / "graph_level_similarity_metrics.csv", index=False)

    diff = matrix_registry["masld_same_time_spearman_corr_matrix"] - matrix_registry["mimic_same_time_spearman_corr_matrix"]
    save_matrix(diff, "static_spearman_masld_minus_mimic_matrix")
    plot_heatmap(diff, "MASLD minus MIMIC static association", OUT_DIR / "figure5d_static_differential_heatmap")
    shared = static_classes[static_classes["edge_class"] == "conserved"]
    plot_network(shared, "Conserved static association edges", OUT_DIR / "figure5c_conserved_static_network")

    audit = {
        "status": "complete",
        "masld_same_time_correlation_matrix": (OUT_DIR / "masld_same_time_spearman_corr_matrix.csv").exists(),
        "mimic_same_time_correlation_matrix": (OUT_DIR / "mimic_same_time_spearman_corr_matrix.csv").exists(),
        "masld_lagged_influence_matrix": (OUT_DIR / "masld_lagged_influence_matrix.csv").exists(),
        "mimic_lagged_influence_matrix": (OUT_DIR / "mimic_lagged_influence_matrix.csv").exists(),
        "masld_counterfactual_response_matrix": (OUT_DIR / "masld_counterfactual_response_matrix.csv").exists(),
        "mimic_counterfactual_response_matrix": (OUT_DIR / "mimic_counterfactual_response_matrix.csv").exists(),
        "shared_specific_reversed_edge_tables": (OUT_DIR / "shared_specific_reversed_static_edges.csv").exists() and (OUT_DIR / "shared_specific_reversed_lagged_edges.csv").exists(),
        "bootstrap_ci_and_fdr": (OUT_DIR / "all_edge_statistics_with_bootstrap_fdr.csv").exists(),
        "graph_level_similarity_metrics": (OUT_DIR / "graph_level_similarity_metrics.csv").exists(),
        "n_bootstrap": N_BOOT,
        "edge_threshold": EDGE_THRESHOLD,
        "min_pair_n": MIN_PAIR_N,
        "features": COMMON_FEATURES,
    }
    if not all(v for k, v in audit.items() if isinstance(v, bool)):
        audit["status"] = "incomplete"
    (OUT_DIR / "sixth_association_completion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_summary_doc(static_classes, lag_classes, similarities, audit)
    print(f"Saved association network analysis outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
