from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_one_run
from src.utils.config import load_yaml


MAIN_ROOT = ROOT / "results" / "masld" / "main"
OUT_DIR = ROOT / "results" / "masld" / "fourth_benchmark"
SEEDS = [0, 1, 2, 3, 4]
ABLATION_MODELS = ["gru", "gru_gnet"]
ALL_MODELS = [
    "mlp",
    "mlp_gobs",
    "mlp_gnet",
    "mlp_gnet_knn",
    "mlp_gnet_trans",
    "mlp_gnet_trans_knn",
    "rnn",
    "rnn_gobs",
    "rnn_gnet",
    "rnn_gnet_knn",
    "rnn_gnet_trans",
    "rnn_gnet_trans_knn",
    "gru",
    "gru_gobs",
    "gru_gnet",
    "gru_gnet_knn",
    "gru_gnet_trans",
    "gru_gnet_trans_knn",
    "transformer",
    "transformer_gobs",
    "transformer_gnet",
    "transformer_gnet_knn",
    "transformer_gnet_trans",
    "transformer_gnet_trans_knn",
]
MAIN_DISPLAY_MODELS = [
    "gru",
    "gru_gobs",
    "gru_gnet",
    "gru_gnet_knn",
    "gru_gnet_trans",
    "transformer",
    "transformer_gnet",
]


def read_feature_names() -> list[str]:
    with h5py.File(ROOT / "data" / "masld" / "datasets.h5", "r") as h5:
        values = h5["meta/state_feature_names"][()]
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def r2_score_masked(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    valid = mask > 0
    if valid.sum() < 2:
        return np.nan
    y = target[valid]
    yhat = pred[valid]
    ss_res = float(((yhat - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return np.nan
    return 1.0 - ss_res / ss_tot


def compute_feature_metrics_for_npz(path: Path, feature_names: list[str]) -> pd.DataFrame:
    data = np.load(path)
    pred = data["pred"]
    target = data["target"]
    mask = data["mask"]
    rows = []
    for idx, feature in enumerate(feature_names):
        valid = mask[:, idx] > 0
        diff = pred[:, idx][valid] - target[:, idx][valid]
        rows.append(
            {
                "feature": feature,
                "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else np.nan,
                "mae": float(np.mean(np.abs(diff))) if diff.size else np.nan,
                "r2": r2_score_masked(pred[:, idx], target[:, idx], mask[:, idx]),
                "valid_target_count": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_main_results(feature_names: list[str]) -> None:
    summary = pd.read_csv(MAIN_ROOT / "aggregate_summary_5seed.csv")
    summary["rank_by_rmse"] = summary["rmse_mean"].rank(method="min").astype(int)
    summary.sort_values("rmse_mean").to_csv(OUT_DIR / "main_model_summary_ranked.csv", index=False)
    summary[summary["model"].isin(MAIN_DISPLAY_MODELS)].sort_values("rmse_mean").to_csv(
        OUT_DIR / "main_text_model_summary.csv",
        index=False,
    )

    feature_rows = []
    for model in ALL_MODELS:
        for seed in SEEDS:
            pred_path = MAIN_ROOT / model / f"seed_{seed}" / "predictions.npz"
            if not pred_path.exists():
                continue
            df = compute_feature_metrics_for_npz(pred_path, feature_names)
            df["model"] = model
            df["seed"] = seed
            feature_rows.append(df)
    feature_all = pd.concat(feature_rows, ignore_index=True)
    feature_all.to_csv(OUT_DIR / "feature_metrics_all_models_all_seeds.csv", index=False)
    agg = (
        feature_all.groupby(["model", "feature"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            r2_mean=("r2", "mean"),
            r2_sd=("r2", "std"),
            valid_target_count_mean=("valid_target_count", "mean"),
        )
    )
    agg.to_csv(OUT_DIR / "feature_metrics_summary_5seed.csv", index=False)
    agg[agg["model"].isin(MAIN_DISPLAY_MODELS)].to_csv(
        OUT_DIR / "feature_metrics_main_text_models.csv",
        index=False,
    )
    plot_main_results(summary)
    plot_feature_heatmap(agg)


def plot_main_results(summary: pd.DataFrame) -> None:
    df = summary[summary["model"].isin(MAIN_DISPLAY_MODELS)].copy()
    df["model"] = pd.Categorical(df["model"], MAIN_DISPLAY_MODELS, ordered=True)
    df = df.sort_values("model")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(df["model"].astype(str), df["rmse_mean"], yerr=df["rmse_sd"], capsize=4, color="#4477AA")
    ax.set_ylabel("Macro RMSE")
    ax.set_title("MASLD next-visit prediction benchmark")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure3a_masld_model_rmse.png", dpi=220)
    fig.savefig(OUT_DIR / "figure3a_masld_model_rmse.svg")
    plt.close(fig)


def plot_feature_heatmap(feature_summary: pd.DataFrame) -> None:
    df = feature_summary[feature_summary["model"].isin(["gru", "gru_gobs", "gru_gnet", "gru_gnet_knn", "transformer", "transformer_gnet"])].copy()
    pivot = df.pivot(index="feature", columns="model", values="rmse_mean")
    pivot = pivot[[c for c in ["gru", "gru_gobs", "gru_gnet", "gru_gnet_knn", "transformer", "transformer_gnet"] if c in pivot.columns]]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Feature-wise RMSE by MASLD model")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("RMSE")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iat[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if pivot.iat[i, j] > pivot.to_numpy().mean() else "black")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure3b_feature_wise_rmse_heatmap.png", dpi=220)
    fig.savefig(OUT_DIR / "figure3b_feature_wise_rmse_heatmap.svg")
    plt.close(fig)


def run_one_ablation(*, model: str, seed: int, history_length: int, output_dir: Path, use_time_delta: bool, model_use_time_delta: bool, gpu_id: int) -> None:
    status_path = output_dir / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text()).get("status")
            if status == "completed":
                return
        except Exception:
            pass
    dataset_config = load_yaml(ROOT / "config" / "dataset" / "masld.yaml")
    dataset_config["use_time_delta"] = bool(use_time_delta)
    dataset_config["dataset"]["use_time_delta"] = bool(use_time_delta)
    config = {
        "dataset": "masld",
        "dataset_config": dataset_config,
        "experiment_group": "fourth_benchmark",
        "output_experiment_group": "fourth_benchmark",
        "model_name": model,
        "seed": seed,
        "epochs": 5,
        "batch_size": 64,
        "history_length": history_length,
        "horizon": 1,
        "require_gpu": False,
        "allow_cpu": True,
        "gpu_id": gpu_id,
        "legacy_dataset": False,
        "use_transition_dataset": True,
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
        "model_use_time_delta": bool(model_use_time_delta),
    }
    train_one_run(config)


def run_ablations(gpu_id: int) -> None:
    for model in ABLATION_MODELS:
        for h in [1, 2, 3]:
            for seed in SEEDS:
                run_one_ablation(
                    model=model,
                    seed=seed,
                    history_length=h,
                    output_dir=OUT_DIR / "history_length_runs" / model / f"h{h}" / f"seed_{seed}",
                    use_time_delta=False,
                    model_use_time_delta=False,
                    gpu_id=gpu_id,
                )
    for model in ABLATION_MODELS:
        for seed in SEEDS:
            run_one_ablation(
                model=model,
                seed=seed,
                history_length=4,
                output_dir=OUT_DIR / "time_delta_runs" / model / "with_delta" / f"seed_{seed}",
                use_time_delta=True,
                model_use_time_delta=True,
                gpu_id=gpu_id,
            )


def read_summary_metrics(path: Path) -> dict[str, float]:
    summary_path = path / "summary.json"
    if summary_path.exists():
        with summary_path.open() as fh:
            data = json.load(fh)
        return {
            "macro_rmse": data.get("test_macro_rmse_all", data.get("macro_rmse_all")),
            "macro_mae": data.get("test_macro_mae_all", data.get("macro_mae_all")),
            "macro_r2": data.get("test_macro_r2_all", data.get("macro_r2_all")),
            "micro_rmse": data.get("test_micro_rmse_all", data.get("micro_rmse_all")),
        }
    with (path / "metrics.json").open() as fh:
        data = json.load(fh)
    return {
        "macro_rmse": data.get("macro_rmse_all"),
        "macro_mae": data.get("macro_mae_all"),
        "macro_r2": data.get("macro_r2_all"),
        "micro_rmse": data.get("micro_rmse_all"),
    }


def summarize_ablations() -> None:
    rows = []
    for model in ABLATION_MODELS:
        for h in [1, 2, 3, 4]:
            for seed in SEEDS:
                if h == 4:
                    run_dir = MAIN_ROOT / model / f"seed_{seed}"
                    source = "main_no_delta_existing"
                else:
                    run_dir = OUT_DIR / "history_length_runs" / model / f"h{h}" / f"seed_{seed}"
                    source = "history_length_run_no_delta"
                metrics = read_summary_metrics(run_dir)
                rows.append({"ablation": "history_length", "model": model, "history_length": h, "seed": seed, "source": source, **metrics})
    hist = pd.DataFrame(rows)
    hist.to_csv(OUT_DIR / "history_length_ablation_all_seeds.csv", index=False)
    hist_summary = hist.groupby(["model", "history_length"], as_index=False).agg(
        rmse_mean=("macro_rmse", "mean"),
        rmse_sd=("macro_rmse", "std"),
        mae_mean=("macro_mae", "mean"),
        mae_sd=("macro_mae", "std"),
        r2_mean=("macro_r2", "mean"),
        r2_sd=("macro_r2", "std"),
    )
    hist_summary.to_csv(OUT_DIR / "history_length_ablation_summary.csv", index=False)
    plot_history_ablation(hist_summary)

    rows = []
    for model in ABLATION_MODELS:
        for condition in ["without_delta", "with_delta"]:
            for seed in SEEDS:
                if condition == "without_delta":
                    run_dir = MAIN_ROOT / model / f"seed_{seed}"
                    source = "main_existing_no_delta"
                else:
                    run_dir = OUT_DIR / "time_delta_runs" / model / "with_delta" / f"seed_{seed}"
                    source = "time_delta_run"
                metrics = read_summary_metrics(run_dir)
                rows.append({"ablation": "time_delta", "model": model, "condition": condition, "seed": seed, "source": source, **metrics})
    td = pd.DataFrame(rows)
    td.to_csv(OUT_DIR / "time_delta_ablation_all_seeds.csv", index=False)
    td_summary = td.groupby(["model", "condition"], as_index=False).agg(
        rmse_mean=("macro_rmse", "mean"),
        rmse_sd=("macro_rmse", "std"),
        mae_mean=("macro_mae", "mean"),
        mae_sd=("macro_mae", "std"),
        r2_mean=("macro_r2", "mean"),
        r2_sd=("macro_r2", "std"),
    )
    td_summary.to_csv(OUT_DIR / "time_delta_ablation_summary.csv", index=False)
    plot_time_delta_ablation(td_summary)


def plot_history_ablation(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for model, df in summary.groupby("model"):
        df = df.sort_values("history_length")
        ax.errorbar(df["history_length"], df["rmse_mean"], yerr=df["rmse_sd"], marker="o", capsize=4, label=model)
    ax.set_xlabel("History length")
    ax.set_ylabel("Macro RMSE")
    ax.set_title("MASLD history length ablation")
    ax.set_xticks([1, 2, 3, 4])
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure3d_history_length_ablation.png", dpi=220)
    fig.savefig(OUT_DIR / "figure3d_history_length_ablation.svg")
    plt.close(fig)


def plot_time_delta_ablation(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = []
    means = []
    sds = []
    for model in ABLATION_MODELS:
        for condition in ["without_delta", "with_delta"]:
            row = summary[(summary["model"] == model) & (summary["condition"] == condition)].iloc[0]
            labels.append(f"{model}\n{condition}")
            means.append(row["rmse_mean"])
            sds.append(row["rmse_sd"])
    ax.bar(labels, means, yerr=sds, capsize=4, color=["#88CCEE", "#44AA99", "#88CCEE", "#44AA99"])
    ax.set_ylabel("Macro RMSE")
    ax.set_title("MASLD time-delta ablation")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "time_delta_ablation_rmse.png", dpi=220)
    fig.savefig(OUT_DIR / "time_delta_ablation_rmse.svg")
    plt.close(fig)


def latent_analysis(feature_names: list[str]) -> None:
    ckpt = torch.load(MAIN_ROOT / "gru_gnet" / "seed_0" / "checkpoint_best.pt", map_location="cpu")
    state = ckpt["model_state"]
    latent = state["latent_embedding.embedding.weight"].detach().cpu().numpy()
    scaler = StandardScaler()
    latent_z = scaler.fit_transform(latent)
    pca = PCA(n_components=2, random_state=0)
    pcs = pca.fit_transform(latent_z)
    tsne = TSNE(n_components=2, random_state=0, init="pca", learning_rate="auto", perplexity=30).fit_transform(latent_z)
    clusters = KMeans(n_clusters=4, random_state=0, n_init=20).fit_predict(latent_z)

    with h5py.File(ROOT / "data" / "masld" / "datasets.h5", "r") as h5:
        x = h5["train/prev_outputs"][()].astype("float32")
        active = h5["train/active_entries"][()].squeeze(-1)
        static = h5["train/static_features"][()].astype("float32")
        patient_ids = h5["train/patient_ids"][()]
    baseline = np.full((x.shape[0], x.shape[-1]), np.nan, dtype="float32")
    for i in range(x.shape[0]):
        valid = np.where(active[i] > 0)[0]
        if len(valid):
            baseline[i] = x[i, valid[0]]
    patient_keys = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in patient_ids]
    df = pd.DataFrame(
        {
            "patient_key": patient_keys,
            "latent_pc1": pcs[:, 0],
            "latent_pc2": pcs[:, 1],
            "latent_tsne1": tsne[:, 0],
            "latent_tsne2": tsne[:, 1],
            "latent_cluster": clusters,
            "gender": static[:, 0],
            "baseline_age": static[:, 1],
        }
    )
    for idx, feature in enumerate(feature_names):
        df[f"baseline_{feature}"] = baseline[:, idx]
    df.to_csv(OUT_DIR / "gru_gnet_seed0_latent_phenotypes.csv", index=False)

    corr_rows = []
    variables = ["baseline_age"] + [f"baseline_{f}" for f in feature_names]
    for var in variables:
        valid = np.isfinite(df[var].to_numpy())
        if valid.sum() < 10:
            continue
        for pc in ["latent_pc1", "latent_pc2"]:
            corr = np.corrcoef(df.loc[valid, pc], df.loc[valid, var])[0, 1]
            corr_rows.append({"latent_axis": pc, "variable": var, "pearson_r": float(corr), "n": int(valid.sum())})
    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "latent_feature_correlations.csv", index=False)

    cluster_summary = df.groupby("latent_cluster")[["baseline_age"] + [f"baseline_{f}" for f in feature_names]].mean(numeric_only=True)
    cluster_summary.to_csv(OUT_DIR / "latent_cluster_baseline_feature_means.csv")
    plot_latent(df)
    plot_latent_correlations(pd.DataFrame(corr_rows))


def plot_latent(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    sc0 = axes[0].scatter(df["latent_pc1"], df["latent_pc2"], c=df["latent_cluster"], s=8, cmap="tab10", alpha=0.7)
    axes[0].set_title("GRU-GNet patient latent PCA")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    fig.colorbar(sc0, ax=axes[0], label="Cluster")
    sc1 = axes[1].scatter(df["latent_tsne1"], df["latent_tsne2"], c=df["baseline_FIB-4"], s=8, cmap="viridis", alpha=0.7)
    axes[1].set_title("GRU-GNet patient latent t-SNE")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    fig.colorbar(sc1, ax=axes[1], label="Baseline FIB-4")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure3c_patient_latent_pca_tsne.png", dpi=220)
    fig.savefig(OUT_DIR / "figure3c_patient_latent_pca_tsne.svg")
    plt.close(fig)


def plot_latent_correlations(corr: pd.DataFrame) -> None:
    top = corr.reindex(corr["pearson_r"].abs().sort_values(ascending=False).index).head(20)
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = top["latent_axis"] + " vs " + top["variable"].str.replace("baseline_", "", regex=False)
    colors = ["#CC6677" if v < 0 else "#4477AA" for v in top["pearson_r"]]
    ax.barh(labels, top["pearson_r"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson r")
    ax.set_title("Top latent-feature correlations")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "latent_feature_correlation_top20.png", dpi=220)
    fig.savefig(OUT_DIR / "latent_feature_correlation_top20.svg")
    plt.close(fig)


def audit_completion() -> None:
    audit = {
        "main_5seed_complete": False,
        "all_model_seed_counts": {},
        "feature_metrics_summary": (OUT_DIR / "feature_metrics_summary_5seed.csv").exists(),
        "history_length_ablation": (OUT_DIR / "history_length_ablation_summary.csv").exists(),
        "time_delta_ablation": (OUT_DIR / "time_delta_ablation_summary.csv").exists(),
        "latent_phenotype": (OUT_DIR / "gru_gnet_seed0_latent_phenotypes.csv").exists(),
        "task_definition_documented": True,
    }
    for model in ALL_MODELS:
        count = sum((MAIN_ROOT / model / f"seed_{seed}" / "status.json").exists() for seed in SEEDS)
        audit["all_model_seed_counts"][model] = count
    audit["main_5seed_complete"] = all(count == 5 for count in audit["all_model_seed_counts"].values())
    audit["status"] = "complete" if all(
        [
            audit["main_5seed_complete"],
            audit["feature_metrics_summary"],
            audit["history_length_ablation"],
            audit["time_delta_ablation"],
            audit["latent_phenotype"],
        ]
    ) else "incomplete"
    (OUT_DIR / "fourth_benchmark_completion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def write_readme() -> None:
    text = """# MASLD Fourth Benchmark Outputs

This directory contains completed outputs for the MASLD prediction benchmark.

Key files:

- `main_model_summary_ranked.csv`: all 24 model variants, 5-seed aggregate.
- `main_text_model_summary.csv`: main-text subset.
- `feature_metrics_summary_5seed.csv`: feature-wise RMSE/MAE/R2/count summary.
- `history_length_ablation_summary.csv`: GRU and GRU-GNet history length ablation.
- `time_delta_ablation_summary.csv`: GRU and GRU-GNet time-delta ablation.
- `gru_gnet_seed0_latent_phenotypes.csv`: patient latent PCA/t-SNE/clusters.
- `fourth_benchmark_completion_audit.json`: completion audit.

Figures:

- `figure3a_masld_model_rmse.png`
- `figure3b_feature_wise_rmse_heatmap.png`
- `figure3c_patient_latent_pca_tsne.png`
- `figure3d_history_length_ablation.png`
- `time_delta_ablation_rmse.png`
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feature_names = read_feature_names()
    aggregate_main_results(feature_names)
    if args.run_ablations:
        run_ablations(args.gpu_id)
    summarize_ablations()
    latent_analysis(feature_names)
    write_readme()
    audit_completion()
    print(f"Saved MASLD fourth benchmark outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
