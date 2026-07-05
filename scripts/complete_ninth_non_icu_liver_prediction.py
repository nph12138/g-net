from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_one_run
from src.utils.config import load_yaml


OUT_DIR = ROOT / "results" / "mimic" / "ninth_non_icu_liver_prediction"
DATASETS = {
    "core": ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_24h_5step.h5",
    "clinical_static": ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_clinical_static_24h_5step.h5",
    "clinical_treatment": ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_clinical_treatment_24h_5step.h5",
}
SEEDS = [0, 1, 2, 3, 4]
MAIN_MODELS = [
    "gru",
    "gru_gobs",
    "gru_gnet",
    "gru_gnet_knn",
    "gru_gnet_trans",
    "gru_gnet_trans_knn",
    "transformer",
    "transformer_gnet",
]


def read_h5_names(path: Path, key: str) -> list[str]:
    with h5py.File(path, "r") as h5:
        values = h5[key][()]
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def dataset_config(path: Path) -> dict:
    base = load_yaml(ROOT / "config" / "dataset" / "mimic.yaml")
    base["data_path"] = str(path.relative_to(ROOT))
    base["history_length"] = 4
    base["batch_size"] = 64
    base["standardization"] = "train_split_only"
    return base


def run_one(*, data_version: str, model: str, seed: int, gpu_id: int) -> None:
    data_path = DATASETS[data_version]
    output_dir = OUT_DIR / data_version / model / f"seed_{seed}"
    status_path = output_dir / "status.json"
    if status_path.exists():
        try:
            if json.loads(status_path.read_text()).get("status") == "completed":
                return
        except Exception:
            pass
    config = {
        "dataset": "mimic",
        "dataset_config": dataset_config(data_path),
        "experiment_group": f"ninth_non_icu_liver_{data_version}",
        "output_experiment_group": f"ninth_non_icu_liver_{data_version}",
        "model_name": model,
        "seed": seed,
        "epochs": 5,
        "batch_size": 64,
        "history_length": 4,
        "horizon": 1,
        "require_gpu": False,
        "allow_cpu": True,
        "gpu_id": gpu_id,
        "legacy_dataset": False,
        "use_transition_dataset": False,
        "output_dir": str(output_dir),
        "dry_run": False,
        "max_train_batches": None,
        "max_val_batches": None,
        "max_test_batches": None,
        "max_samples": None,
        "no_synthetic_fallback": False,
        "allow_synthetic_fallback": False,
        "adaptation_steps": 20,
        "latent_init": "zero",
    }
    train_one_run(config)


def run_experiments(data_versions: list[str], gpu_id: int) -> None:
    for data_version in data_versions:
        for model in MAIN_MODELS:
            for seed in SEEDS:
                run_one(data_version=data_version, model=model, seed=seed, gpu_id=gpu_id)


def masked_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    rmses = []
    maes = []
    r2s = []
    for idx in range(pred.shape[1]):
        valid = mask[:, idx] > 0
        if valid.sum() == 0:
            continue
        diff = pred[:, idx][valid] - target[:, idx][valid]
        rmses.append(float(np.sqrt(np.mean(diff**2))))
        maes.append(float(np.mean(np.abs(diff))))
        if valid.sum() > 1:
            y = target[:, idx][valid]
            ss_res = float((diff**2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            if ss_tot > 0:
                r2s.append(1.0 - ss_res / ss_tot)
    valid_all = mask > 0
    diff_all = pred[valid_all] - target[valid_all]
    return {
        "macro_rmse": float(np.mean(rmses)) if rmses else np.nan,
        "macro_mae": float(np.mean(maes)) if maes else np.nan,
        "macro_r2": float(np.mean(r2s)) if r2s else np.nan,
        "micro_rmse": float(np.sqrt(np.mean(diff_all**2))) if diff_all.size else np.nan,
        "micro_mae": float(np.mean(np.abs(diff_all))) if diff_all.size else np.nan,
    }


def feature_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, features: list[str]) -> pd.DataFrame:
    rows = []
    for idx, feature in enumerate(features):
        valid = mask[:, idx] > 0
        diff = pred[:, idx][valid] - target[:, idx][valid]
        y = target[:, idx][valid]
        r2 = np.nan
        if valid.sum() > 1:
            ss_tot = float(((y - y.mean()) ** 2).sum())
            if ss_tot > 0:
                r2 = 1.0 - float((diff**2).sum()) / ss_tot
        rows.append(
            {
                "feature": feature,
                "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else np.nan,
                "mae": float(np.mean(np.abs(diff))) if diff.size else np.nan,
                "r2": float(r2) if np.isfinite(r2) else np.nan,
                "valid_target_count": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize_run(run_dir: Path, features: list[str], expected_final_transitions: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    z = np.load(run_dir / "predictions.npz")
    pred, target, mask = z["pred"], z["target"], z["mask"]
    all_metrics = masked_metrics(pred, target, mask)
    feat_all = feature_metrics(pred, target, mask, features)
    if pred.shape[0] == expected_final_transitions:
        final_idx = np.ones(pred.shape[0], dtype=bool)
    else:
        final_idx = np.arange(pred.shape[0]) % 4 == 3
    final_metrics = masked_metrics(pred[final_idx], target[final_idx], mask[final_idx])
    feat_final = feature_metrics(pred[final_idx], target[final_idx], mask[final_idx], features)
    metrics = all_metrics | {f"final_{k}": v for k, v in final_metrics.items()}
    metrics["n_all_transitions"] = int(pred.shape[0])
    metrics["n_final_transitions"] = int(final_idx.sum())
    return metrics, feat_all, feat_final


def aggregate(data_versions: list[str]) -> None:
    rows = []
    feature_rows = []
    for data_version in data_versions:
        data_path = DATASETS[data_version]
        features = read_h5_names(data_path, "meta/feature_names")
        with h5py.File(data_path, "r") as h5:
            expected_final = int(h5["test/hadm_ids"].shape[0])
        for model in MAIN_MODELS:
            for seed in SEEDS:
                run_dir = OUT_DIR / data_version / model / f"seed_{seed}"
                if not (run_dir / "predictions.npz").exists():
                    continue
                metrics, feat_all, feat_final = summarize_run(run_dir, features, expected_final)
                rows.append(
                    {
                        "data_version": data_version,
                        "model": model,
                        "seed": seed,
                        **metrics,
                        "run_dir": str(run_dir),
                    }
                )
                for scope, feat in [("all_transitions", feat_all), ("final_transition", feat_final)]:
                    feat = feat.copy()
                    feat["data_version"] = data_version
                    feat["model"] = model
                    feat["seed"] = seed
                    feat["scope"] = scope
                    feature_rows.append(feat)

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(OUT_DIR / "ninth_prediction_all_seed_metrics.csv", index=False)
    if not all_runs.empty:
        summary = all_runs.groupby(["data_version", "model"], as_index=False).agg(
            n=("seed", "count"),
            rmse_mean=("macro_rmse", "mean"),
            rmse_sd=("macro_rmse", "std"),
            mae_mean=("macro_mae", "mean"),
            mae_sd=("macro_mae", "std"),
            r2_mean=("macro_r2", "mean"),
            r2_sd=("macro_r2", "std"),
            final_rmse_mean=("final_macro_rmse", "mean"),
            final_rmse_sd=("final_macro_rmse", "std"),
            final_mae_mean=("final_macro_mae", "mean"),
            final_mae_sd=("final_macro_mae", "std"),
            final_r2_mean=("final_macro_r2", "mean"),
            final_r2_sd=("final_macro_r2", "std"),
        )
        summary.to_csv(OUT_DIR / "ninth_prediction_summary_5seed.csv", index=False)
    if feature_rows:
        feat = pd.concat(feature_rows, ignore_index=True)
        feat.to_csv(OUT_DIR / "ninth_feature_metrics_all_seeds.csv", index=False)
        feat.groupby(["data_version", "model", "scope", "feature"], as_index=False).agg(
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            r2_mean=("r2", "mean"),
            r2_sd=("r2", "std"),
            valid_target_count_mean=("valid_target_count", "mean"),
        ).to_csv(OUT_DIR / "ninth_feature_metrics_summary_5seed.csv", index=False)
    audit_knn(data_versions)
    write_audit(data_versions)


def audit_knn(data_versions: list[str]) -> None:
    rows = []
    pairs = [("gru_gnet", "gru_gnet_knn"), ("gru_gnet_trans", "gru_gnet_trans_knn")]
    for data_version in data_versions:
        for left, right in pairs:
            for seed in SEEDS:
                lp = OUT_DIR / data_version / left / f"seed_{seed}" / "predictions.npz"
                rp = OUT_DIR / data_version / right / f"seed_{seed}" / "predictions.npz"
                if not lp.exists() or not rp.exists():
                    continue
                a = np.load(lp)["pred"]
                b = np.load(rp)["pred"]
                diff = np.abs(a - b)
                rows.append(
                    {
                        "data_version": data_version,
                        "pair": f"{left} vs {right}",
                        "seed": seed,
                        "predictions_identical": bool(np.allclose(a, b, rtol=0, atol=0)),
                        "max_abs_diff": float(diff.max()),
                        "mean_abs_diff": float(diff.mean()),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT_DIR / "ninth_knn_prediction_difference_audit.csv", index=False)


def write_audit(data_versions: list[str]) -> None:
    counts = {}
    for data_version in data_versions:
        counts[data_version] = {
            model: sum((OUT_DIR / data_version / model / f"seed_{seed}" / "status.json").exists() for seed in SEEDS)
            for model in MAIN_MODELS
        }
    audit = {
        "status": "complete" if counts and all(v == 5 for d in counts.values() for v in d.values()) else "incomplete",
        "data_versions": data_versions,
        "model_seed_counts": counts,
        "summary_exists": (OUT_DIR / "ninth_prediction_summary_5seed.csv").exists(),
        "feature_metrics_exists": (OUT_DIR / "ninth_feature_metrics_summary_5seed.csv").exists(),
        "knn_audit_exists": (OUT_DIR / "ninth_knn_prediction_difference_audit.csv").exists(),
    }
    (OUT_DIR / "ninth_prediction_completion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def parse_data_versions(value: str) -> list[str]:
    if value == "both":
        return ["core", "clinical_static"]
    if value == "all":
        return ["core", "clinical_static", "clinical_treatment"]
    if value not in DATASETS:
        raise ValueError(f"Unknown data version: {value}")
    return [value]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-version", choices=["core", "clinical_static", "clinical_treatment", "both", "all"], default="core")
    parser.add_argument("--run-experiments", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_versions = parse_data_versions(args.data_version)
    if args.run_experiments:
        run_experiments(data_versions, args.gpu_id)
    aggregate(data_versions)
    print(f"Saved ninth non-ICU liver prediction outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
