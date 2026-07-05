from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_one_run
from src.utils.config import load_yaml


OUT_DIR = ROOT / "results" / "mimic" / "fifth_benchmark"
DATA_DIR = ROOT / "data" / "mimic"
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
SENSITIVITY_MODELS = ["gru", "gru_gnet"]
WINDOWS = {
    "24h_5step": {
        "path": "data/mimic/mimic_masld_like_24h_5step.h5",
        "history_length": 4,
        "transitions_per_admission": 4,
        "primary": True,
    },
    "12h_5step": {
        "path": "data/mimic/mimic_masld_like_12h_5step.h5",
        "history_length": 4,
        "transitions_per_admission": 4,
        "primary": False,
    },
    "48h_3step": {
        "path": "data/mimic/mimic_masld_like_48h_3step.h5",
        "history_length": 4,
        "transitions_per_admission": 2,
        "primary": False,
    },
}
CORE_FEATURES = ["FIB-4", "AST_test", "ALT_test", "PLT#_test", "ALP_test", "TBIL_test", "ALB_test", "bmi"]
EXTENDED_FEATURES = ["GGT_test", "Glu_test", "TG_test", "HDL-C_test", "LDL-C_test", "TC_test"]


def read_h5_names(path: Path, key: str) -> list[str]:
    with h5py.File(path, "r") as h5:
        values = h5[key][()]
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def build_dataset_config(window: str) -> dict:
    base = load_yaml(ROOT / "config" / "dataset" / "mimic.yaml")
    base["data_path"] = WINDOWS[window]["path"]
    base["history_length"] = WINDOWS[window]["history_length"]
    base["batch_size"] = 64
    base["standardization"] = "train_split_only"
    return base


def run_one(*, model: str, seed: int, window: str, output_dir: Path, gpu_id: int) -> None:
    status_path = output_dir / "status.json"
    if status_path.exists():
        try:
            if json.loads(status_path.read_text()).get("status") == "completed":
                return
        except Exception:
            pass
    dataset_config = build_dataset_config(window)
    config = {
        "dataset": "mimic",
        "dataset_config": dataset_config,
        "experiment_group": "fifth_benchmark",
        "output_experiment_group": "fifth_benchmark",
        "model_name": model,
        "seed": seed,
        "epochs": 5,
        "batch_size": 64,
        "history_length": WINDOWS[window]["history_length"],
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


def run_experiments(gpu_id: int) -> None:
    for model in MAIN_MODELS:
        for seed in SEEDS:
            run_one(
                model=model,
                seed=seed,
                window="24h_5step",
                output_dir=OUT_DIR / "main_24h_5step" / model / f"seed_{seed}",
                gpu_id=gpu_id,
            )
    for window in ["12h_5step", "48h_3step"]:
        for model in SENSITIVITY_MODELS:
            for seed in SEEDS:
                run_one(
                    model=model,
                    seed=seed,
                    window=window,
                    output_dir=OUT_DIR / "sensitivity" / window / model / f"seed_{seed}",
                    gpu_id=gpu_id,
                )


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


def summarize_run_dir(
    run_dir: Path,
    features: list[str],
    transitions_per_admission: int,
    expected_final_transitions: int,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    z = np.load(run_dir / "predictions.npz")
    pred, target, mask = z["pred"], z["target"], z["mask"]
    all_metrics = masked_metrics(pred, target, mask)
    feat_all = feature_metrics(pred, target, mask, features)
    if pred.shape[0] == expected_final_transitions:
        # Transition-level adaptation evaluation emits only the final held-out
        # transition per admission. Do not sub-sample those predictions again.
        final_idx = np.ones(pred.shape[0], dtype=bool)
    else:
        final_idx = np.arange(pred.shape[0]) % transitions_per_admission == (transitions_per_admission - 1)
    final_metrics = masked_metrics(pred[final_idx], target[final_idx], mask[final_idx])
    feat_final = feature_metrics(pred[final_idx], target[final_idx], mask[final_idx], features)
    panel = panel_metrics(pred[final_idx], target[final_idx], mask[final_idx], features)
    return all_metrics | {f"final_{k}": v for k, v in final_metrics.items()} | panel, feat_all, feat_final, {
        "n_all_transitions": int(pred.shape[0]),
        "n_final_transitions": int(final_idx.sum()),
    }


def panel_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, features: list[str]) -> dict[str, float]:
    out = {}
    for panel_name, names in [("core", CORE_FEATURES), ("extended", EXTENDED_FEATURES)]:
        idx = [features.index(name) for name in names if name in features]
        metrics = masked_metrics(pred[:, idx], target[:, idx], mask[:, idx]) if idx else {}
        for key, value in metrics.items():
            out[f"final_{panel_name}_{key}"] = value
    return out


def aggregate_results() -> None:
    rows = []
    feature_rows = []
    final_feature_rows = []
    for group, window, models in [
        ("main_24h_5step", "24h_5step", MAIN_MODELS),
        ("sensitivity/12h_5step", "12h_5step", SENSITIVITY_MODELS),
        ("sensitivity/48h_3step", "48h_3step", SENSITIVITY_MODELS),
    ]:
        data_path = ROOT / WINDOWS[window]["path"]
        features = read_h5_names(data_path, "meta/feature_names")
        transitions = WINDOWS[window]["transitions_per_admission"]
        with h5py.File(data_path, "r") as h5:
            expected_final_transitions = int(h5["test/hadm_ids"].shape[0])
        for model in models:
            for seed in SEEDS:
                run_dir = OUT_DIR / group / model / f"seed_{seed}"
                metrics, feat_all, feat_final, counts = summarize_run_dir(
                    run_dir,
                    features,
                    transitions,
                    expected_final_transitions,
                )
                rows.append({"window": window, "model": model, "seed": seed, **metrics, **counts, "run_dir": str(run_dir)})
                feat_all["window"] = window
                feat_all["model"] = model
                feat_all["seed"] = seed
                feat_all["scope"] = "all_transitions"
                feat_final["window"] = window
                feat_final["model"] = model
                feat_final["seed"] = seed
                feat_final["scope"] = "final_transition"
                feature_rows.append(feat_all)
                final_feature_rows.append(feat_final)
    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(OUT_DIR / "mimic_prediction_all_seed_metrics.csv", index=False)
    summary = all_runs.groupby(["window", "model"], as_index=False).agg(
        n=("seed", "count"),
        rmse_mean=("macro_rmse", "mean"),
        rmse_sd=("macro_rmse", "std"),
        mae_mean=("macro_mae", "mean"),
        mae_sd=("macro_mae", "std"),
        r2_mean=("macro_r2", "mean"),
        r2_sd=("macro_r2", "std"),
        micro_rmse_mean=("micro_rmse", "mean"),
        micro_rmse_sd=("micro_rmse", "std"),
        final_rmse_mean=("final_macro_rmse", "mean"),
        final_rmse_sd=("final_macro_rmse", "std"),
        final_mae_mean=("final_macro_mae", "mean"),
        final_mae_sd=("final_macro_mae", "std"),
        final_r2_mean=("final_macro_r2", "mean"),
        final_r2_sd=("final_macro_r2", "std"),
        final_core_rmse_mean=("final_core_macro_rmse", "mean"),
        final_extended_rmse_mean=("final_extended_macro_rmse", "mean"),
    )
    summary.to_csv(OUT_DIR / "mimic_prediction_summary_5seed.csv", index=False)
    main = summary[summary["window"] == "24h_5step"].sort_values("final_rmse_mean")
    main.to_csv(OUT_DIR / "mimic_main_24h_model_summary.csv", index=False)
    feat = pd.concat(feature_rows + final_feature_rows, ignore_index=True)
    feat.to_csv(OUT_DIR / "mimic_feature_metrics_all_seeds.csv", index=False)
    feat_summary = feat.groupby(["window", "model", "scope", "feature"], as_index=False).agg(
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_sd=("r2", "std"),
        valid_target_count_mean=("valid_target_count", "mean"),
    )
    feat_summary.to_csv(OUT_DIR / "mimic_feature_metrics_summary_5seed.csv", index=False)
    audit_knn()
    write_qc()
    plot_figures(summary, feat_summary)
    audit_completion()


def audit_knn() -> None:
    pairs = [("gru_gnet", "gru_gnet_knn"), ("gru_gnet_trans", "gru_gnet_trans_knn")]
    rows = []
    for left, right in pairs:
        for seed in SEEDS:
            a = np.load(OUT_DIR / "main_24h_5step" / left / f"seed_{seed}" / "predictions.npz")["pred"]
            b = np.load(OUT_DIR / "main_24h_5step" / right / f"seed_{seed}" / "predictions.npz")["pred"]
            diff = np.abs(a - b)
            rows.append(
                {
                    "pair": f"{left} vs {right}",
                    "seed": seed,
                    "predictions_identical": bool(np.allclose(a, b, rtol=0, atol=0)),
                    "max_abs_diff": float(diff.max()),
                    "mean_abs_diff": float(diff.mean()),
                }
            )
    pd.DataFrame(rows).to_csv(OUT_DIR / "knn_prediction_difference_audit.csv", index=False)


def write_qc() -> None:
    cohort_rows = []
    feature_rows = []
    time_rows = []
    for window, info in WINDOWS.items():
        summary = json.load(open(DATA_DIR / f"mimic_masld_like_{window}.summary.json"))
        for split in summary["splits"]:
            cohort_rows.append({"window": window, **split})
        fq = pd.read_csv(DATA_DIR / f"mimic_masld_like_{window}.feature_qc.csv")
        fq["window"] = window
        feature_rows.append(fq)
        tq = pd.read_csv(DATA_DIR / f"mimic_masld_like_{window}.timebin_qc.csv")
        tq["window"] = window
        time_rows.append(tq)
    cohort = pd.DataFrame(cohort_rows)
    add_los_icu_qc(cohort)
    cohort.to_csv(OUT_DIR / "mimic_cohort_qc.csv", index=False)
    feature_qc = pd.concat(feature_rows, ignore_index=True)
    feature_qc.to_csv(OUT_DIR / "mimic_feature_qc.csv", index=False)
    pd.concat(time_rows, ignore_index=True).to_csv(OUT_DIR / "mimic_timebin_qc.csv", index=False)


def add_los_icu_qc(cohort: pd.DataFrame) -> None:
    admissions_path = ROOT.parent.parent / "data" / "mimic-iv-3.1" / "hosp" / "admissions.csv"
    icu_path = ROOT.parent.parent / "data" / "mimic-iv-3.1" / "icu" / "icustays.csv"
    # ROOT is /mnt/sda/nph/project/g-net, so fallback to explicit location if relative guess is wrong.
    admissions_path = Path("/mnt/sda/nph/data/mimic-iv-3.1/hosp/admissions.csv")
    icu_path = Path("/mnt/sda/nph/data/mimic-iv-3.1/icu/icustays.csv")
    if not admissions_path.exists():
        cohort["los_hours_median"] = np.nan
        cohort["icu_admission_ratio"] = np.nan
        return
    admissions = pd.read_csv(admissions_path, usecols=["hadm_id", "admittime", "dischtime"])
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
    admissions["los_hours"] = (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / 3600.0
    icu_hadm = set()
    if icu_path.exists():
        icu_hadm = set(pd.read_csv(icu_path, usecols=["hadm_id"])["hadm_id"].dropna().astype(int))
    for idx, row in cohort.iterrows():
        window = row["window"]
        split = row["split"]
        with h5py.File(ROOT / WINDOWS[window]["path"], "r") as h5:
            hadm = h5[f"{split}/hadm_ids"][()].astype(int)
        los = admissions[admissions["hadm_id"].isin(hadm)]["los_hours"]
        cohort.loc[idx, "los_hours_median"] = float(los.median()) if len(los) else np.nan
        cohort.loc[idx, "los_hours_iqr_25"] = float(los.quantile(0.25)) if len(los) else np.nan
        cohort.loc[idx, "los_hours_iqr_75"] = float(los.quantile(0.75)) if len(los) else np.nan
        cohort.loc[idx, "icu_admission_ratio"] = float(np.isin(hadm, list(icu_hadm)).mean()) if len(hadm) else np.nan


def plot_figures(summary: pd.DataFrame, feat_summary: pd.DataFrame) -> None:
    main = summary[summary["window"] == "24h_5step"].copy()
    order = MAIN_MODELS
    main["model"] = pd.Categorical(main["model"], order, ordered=True)
    main = main.sort_values("model")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(main["model"].astype(str), main["final_rmse_mean"], yerr=main["final_rmse_sd"], capsize=4, color="#66AA88")
    ax.set_ylabel("Final-transition Macro RMSE")
    ax.set_title("MIMIC 24h x 5step prediction benchmark")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure4a_mimic_model_rmse.png", dpi=220)
    fig.savefig(OUT_DIR / "figure4a_mimic_model_rmse.svg")
    plt.close(fig)

    feat = feat_summary[(feat_summary["window"] == "24h_5step") & (feat_summary["scope"] == "final_transition")]
    feat = feat[feat["model"].isin(["gru", "gru_gobs", "gru_gnet", "gru_gnet_knn", "transformer", "transformer_gnet"])]
    pivot = feat.pivot(index="feature", columns="model", values="rmse_mean")
    pivot = pivot[[c for c in ["gru", "gru_gobs", "gru_gnet", "gru_gnet_knn", "transformer", "transformer_gnet"] if c in pivot.columns]]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_title("MIMIC final-transition feature-wise RMSE")
    fig.colorbar(im, ax=ax, label="RMSE")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if pivot.iat[i, j] > pivot.to_numpy().mean() else "black")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure4b_mimic_feature_rmse_heatmap.png", dpi=220)
    fig.savefig(OUT_DIR / "figure4b_mimic_feature_rmse_heatmap.svg")
    plt.close(fig)

    sens = summary[summary["model"].isin(SENSITIVITY_MODELS)].copy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xlabels = []
    means = []
    sds = []
    for window in ["12h_5step", "24h_5step", "48h_3step"]:
        for model in SENSITIVITY_MODELS:
            row = sens[(sens["window"] == window) & (sens["model"] == model)].iloc[0]
            xlabels.append(f"{window}\n{model}")
            means.append(row["final_rmse_mean"])
            sds.append(row["final_rmse_sd"])
    ax.bar(xlabels, means, yerr=sds, capsize=4, color=["#88CCEE", "#44AA99"] * 3)
    ax.set_ylabel("Final-transition Macro RMSE")
    ax.set_title("MIMIC time-window sensitivity")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure4d_time_window_sensitivity.png", dpi=220)
    fig.savefig(OUT_DIR / "figure4d_time_window_sensitivity.svg")
    plt.close(fig)


def audit_completion() -> None:
    main_counts = {}
    for model in MAIN_MODELS:
        main_counts[model] = sum((OUT_DIR / "main_24h_5step" / model / f"seed_{seed}" / "status.json").exists() for seed in SEEDS)
    sens_counts = {}
    for window in ["12h_5step", "48h_3step"]:
        for model in SENSITIVITY_MODELS:
            sens_counts[f"{window}/{model}"] = sum((OUT_DIR / "sensitivity" / window / model / f"seed_{seed}" / "status.json").exists() for seed in SEEDS)
    knn = pd.read_csv(OUT_DIR / "knn_prediction_difference_audit.csv") if (OUT_DIR / "knn_prediction_difference_audit.csv").exists() else pd.DataFrame()
    audit = {
        "status": "complete",
        "main_model_seed_counts": main_counts,
        "sensitivity_seed_counts": sens_counts,
        "main_5seed_complete": all(v == 5 for v in main_counts.values()),
        "sensitivity_complete": all(v == 5 for v in sens_counts.values()),
        "knn_predictions_nonidentical": bool((~knn["predictions_identical"]).all()) if not knn.empty else False,
        "feature_metrics_output": (OUT_DIR / "mimic_feature_metrics_summary_5seed.csv").exists(),
        "final_transition_output": (OUT_DIR / "mimic_prediction_summary_5seed.csv").exists(),
        "coverage_missingness_reported": (OUT_DIR / "mimic_feature_qc.csv").exists() and (OUT_DIR / "mimic_timebin_qc.csv").exists(),
    }
    if not all(
        [
            audit["main_5seed_complete"],
            audit["sensitivity_complete"],
            audit["knn_predictions_nonidentical"],
            audit["feature_metrics_output"],
            audit["final_transition_output"],
            audit["coverage_missingness_reported"],
        ]
    ):
        audit["status"] = "incomplete"
    (OUT_DIR / "fifth_benchmark_completion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def write_readme() -> None:
    text = """# MIMIC Fifth Benchmark Outputs

This directory contains completed MIMIC-IV MASLD-like prediction benchmark
outputs.

Primary data:

```text
data/mimic/mimic_masld_like_24h_5step.h5
```

Primary task:

```text
day1, day2, day3, day4 -> day5
```

Key files:

- `mimic_main_24h_model_summary.csv`
- `mimic_prediction_summary_5seed.csv`
- `mimic_feature_metrics_summary_5seed.csv`
- `knn_prediction_difference_audit.csv`
- `mimic_cohort_qc.csv`
- `mimic_feature_qc.csv`
- `mimic_timebin_qc.csv`
- `fifth_benchmark_completion_audit.json`
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-experiments", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.run_experiments:
        run_experiments(args.gpu_id)
    aggregate_results()
    write_readme()
    print(f"Saved MIMIC fifth benchmark outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
