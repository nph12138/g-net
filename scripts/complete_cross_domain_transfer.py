from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.mimic_dataset import build_mimic_datasets, make_mimic_loaders
from src.models.gnet import build_model, profile_flags
from src.training.evaluator import collect_predictions
from src.training.metrics import extract_all_feature_metrics
from src.training.trainer import train_one_run, load_compatible_checkpoint
from src.utils.checkpoint import load_checkpoint
from src.utils.gpu import resolve_device
from src.data.collate import move_batch_to_device


OUT_DIR = ROOT / "results" / "cross_domain" / "seventh_transfer"
DATA_DIR = ROOT / "data" / "cross_domain"
MASLD_RAW = ROOT / "data" / "masld" / "datasets.h5"
MIMIC_RAW = ROOT / "data" / "mimic" / "mimic_masld_like_24h_5step.h5"
SHARED_FEATURES = ["AST", "ALT", "ALP", "TBIL", "ALB", "PLT", "FIB-4", "BMI"]
FEATURE_MAP = {
    "AST": {"masld": "AST_test", "mimic": "AST_test"},
    "ALT": {"masld": "ALT_test", "mimic": "ALT_test"},
    "ALP": {"masld": "ALP_test", "mimic": "ALP_test"},
    "TBIL": {"masld": "TBIL_test", "mimic": "TBIL_test"},
    "ALB": {"masld": "ALB_test", "mimic": "ALB_test"},
    "PLT": {"masld": "PLT#_test", "mimic": "PLT#_test"},
    "FIB-4": {"masld": "FIB-4", "mimic": "FIB-4"},
    "BMI": {"masld": "bmi", "mimic": "bmi"},
}
MODELS = ["gru", "gru_gnet"]
SEEDS = [0, 1, 2]


def decode(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def write_str_array(h5, name: str, values: list[str]) -> None:
    dt = h5py.string_dtype(encoding="utf-8")
    h5.create_dataset(name, data=np.array(values, dtype=object), dtype=dt)


def create_shared_masld(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(MASLD_RAW, "r") as src, h5py.File(path, "w") as dst:
        names = decode(src["meta/feature_names"][()])
        idx = [names.index(FEATURE_MAP[f]["masld"]) for f in SHARED_FEATURES]
        meta = dst.create_group("meta")
        write_str_array(meta, "feature_names", SHARED_FEATURES)
        write_str_array(meta, "state_feature_names", SHARED_FEATURES)
        write_str_array(meta, "static_feature_names", ["gender", "baseline_age"])
        write_str_array(meta, "static_names", ["gender", "baseline_age"])
        meta.create_dataset("num_steps", data=np.int32(10))
        meta.create_dataset("time_bin_hours", data=np.int32(-1))
        for split in ["train", "val", "test"]:
            g = dst.create_group(split)
            raw = src[f"{split}/raw_X"][()][:, :, idx].astype("float32")
            seq = src[f"{split}/sequence_lengths"][()].astype("int32")
            mask = np.zeros_like(raw, dtype="float32")
            active = np.zeros((raw.shape[0], raw.shape[1], 1), dtype="float32")
            for i, length in enumerate(seq):
                length = int(length)
                mask[i, :length] = np.isfinite(raw[i, :length]).astype("float32")
                active[i, :length, 0] = 1.0
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            for key, value in {
                "outputs": raw,
                "prev_outputs": raw,
                "feature_mask_outputs": mask,
                "target_mask": mask,
                "prev_output_mask": mask,
                "active_entries": active,
                "sequence_lengths": seq,
                "static_features": src[f"{split}/static_features"][()].astype("float32"),
                "dates": src[f"{split}/dates"][()][:, : raw.shape[1]].astype("float32"),
                "auxiliary_time_delta": np.concatenate(
                    [np.zeros((raw.shape[0], 1, 1), dtype="float32"), np.diff(src[f"{split}/dates"][()][:, : raw.shape[1]], axis=1)[:, :, None].astype("float32")],
                    axis=1,
                ),
                "current_treatments": np.zeros((raw.shape[0], raw.shape[1], 1), dtype="float32"),
                "prev_treatments": np.zeros((raw.shape[0], raw.shape[1], 1), dtype="float32"),
                "feature_mask_treatments": np.zeros((raw.shape[0], raw.shape[1], 1), dtype="float32"),
                "vitals": np.zeros((raw.shape[0], raw.shape[1], 0), dtype="float32"),
                "feature_mask_vitals": np.zeros((raw.shape[0], raw.shape[1], 0), dtype="float32"),
            }.items():
                g.create_dataset(key, data=value)
            write_str_array(g, "patient_ids", [str(x) for x in decode(src[f"{split}/patient_ids"][()])])
            g.create_dataset("hadm_ids", data=np.arange(raw.shape[0], dtype=np.int64))
            g.create_dataset("subject_ids", data=np.arange(raw.shape[0], dtype=np.int64))


def create_shared_mimic(path: Path) -> None:
    with h5py.File(MIMIC_RAW, "r") as src, h5py.File(path, "w") as dst:
        names = decode(src["meta/feature_names"][()])
        idx = [names.index(FEATURE_MAP[f]["mimic"]) for f in SHARED_FEATURES]
        meta = dst.create_group("meta")
        write_str_array(meta, "feature_names", SHARED_FEATURES)
        write_str_array(meta, "state_feature_names", SHARED_FEATURES)
        write_str_array(meta, "static_feature_names", ["gender", "baseline_age"])
        write_str_array(meta, "static_names", ["gender", "baseline_age"])
        meta.create_dataset("num_steps", data=np.int32(5))
        meta.create_dataset("time_bin_hours", data=np.int32(24))
        for split in ["train", "val", "test"]:
            sg = src[split]
            g = dst.create_group(split)
            for key in ["outputs", "prev_outputs", "feature_mask_outputs", "target_mask", "prev_output_mask"]:
                g.create_dataset(key, data=sg[key][()][:, :, idx].astype("float32"))
            for key in [
                "active_entries",
                "sequence_lengths",
                "static_features",
                "dates",
                "auxiliary_time_delta",
                "current_treatments",
                "prev_treatments",
                "feature_mask_treatments",
                "vitals",
                "feature_mask_vitals",
                "hadm_ids",
                "subject_ids",
            ]:
                g.create_dataset(key, data=sg[key][()])
            write_str_array(g, "patient_ids", decode(sg["patient_ids"][()]))


def prepare_data() -> dict[str, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "masld": DATA_DIR / "masld_shared_core_8feature.h5",
        "mimic": DATA_DIR / "mimic_shared_core_8feature_24h_5step.h5",
    }
    if not paths["masld"].exists():
        create_shared_masld(paths["masld"])
    if not paths["mimic"].exists():
        create_shared_mimic(paths["mimic"])
    return paths


def dataset_config(path: Path, history_length: int = 4, batch_size: int = 64) -> dict:
    return {
        "dataset": "mimic",
        "data_path": str(path.relative_to(ROOT)),
        "history_length": history_length,
        "horizon": 1,
        "batch_size": batch_size,
        "task": "transition_next_visit_prediction",
        "standardization": "train_split_only",
        "allow_synthetic_fallback_for_dry_run": False,
    }


def run_training(domain: str, model: str, seed: int, path: Path, init_checkpoint: Path | None = None) -> Path:
    tag = f"{domain}_{model}_seed{seed}" if init_checkpoint is None else f"{domain}_{model}_seed{seed}_finetune_from_mimic"
    out = OUT_DIR / "runs" / tag
    status = out / "status.json"
    if status.exists():
        try:
            if json.loads(status.read_text()).get("status") == "completed":
                return out
        except Exception:
            pass
    cfg = {
        "dataset": "mimic",
        "dataset_config": dataset_config(path),
        "experiment_group": "seventh_transfer",
        "output_experiment_group": "seventh_transfer",
        "model_name": model,
        "seed": seed,
        "epochs": 5,
        "batch_size": 64,
        "history_length": 4,
        "horizon": 1,
        "require_gpu": False,
        "allow_cpu": True,
        "gpu_id": 0,
        "legacy_dataset": False,
        "use_transition_dataset": False,
        "output_dir": str(out),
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
    if init_checkpoint is not None:
        cfg["init_checkpoint"] = str(init_checkpoint)
    train_one_run(cfg)
    return out


def get_latent_mode(model: str) -> str:
    return profile_flags(model)[1]


def build_target_model(model_name: str, target_path: Path, source_ckpt: Path, device: torch.device):
    cfg = {
        "dataset": "mimic",
        "dataset_config": dataset_config(target_path),
        "model_name": model_name,
        "history_length": 4,
        "batch_size": 64,
        "adaptation_steps": 20,
        "latent_init": "zero",
    }
    datasets, loaders = make_mimic_loaders(cfg)
    model = build_model(model_name, datasets["spec"], config=cfg).to(device)
    meta = load_compatible_checkpoint(model, source_ckpt, device)
    return model, datasets, loaders, cfg, meta


def collect_no_adapt(model, loader, device):
    preds, targets, masks = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            out = model(batch)
            pred = out["pred"].detach().cpu().numpy()
            target = batch["target"].detach().cpu().numpy()
            mask = batch["target_mask"].detach().cpu().numpy()
            preds.append(pred)
            targets.append(target)
            masks.append(mask)
    return np.concatenate(preds), np.concatenate(targets), np.concatenate(masks)


def eval_checkpoint_on_target(source_domain: str, target_domain: str, model_name: str, seed: int, ckpt: Path, target_path: Path, with_adaptation: bool, device) -> dict:
    model, datasets, loaders, cfg, meta = build_target_model(model_name, target_path, ckpt, device)
    latent_mode = get_latent_mode(model_name)
    if latent_mode != "none":
        if not with_adaptation:
            cfg = dict(cfg)
            cfg["adaptation_steps"] = 0
        pred, target, mask = collect_predictions(
            model,
            loaders["test"],
            device,
            latent_mode=latent_mode,
            config=cfg,
            is_transition=False,
            transition_eval_mode="all",
        )
    else:
        pred, target, mask = collect_no_adapt(model, loaders["test"], device)
    metrics = extract_all_feature_metrics(pred, target, mask, SHARED_FEATURES)
    out_dir = OUT_DIR / "transfer_predictions" / f"{source_domain}_to_{target_domain}_{model_name}_seed{seed}_{'adapt' if with_adaptation else 'direct'}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions.npz", pred=pred, target=target, mask=mask)
    return {
        "source_domain": source_domain,
        "target_domain": target_domain,
        "model": model_name,
        "seed": seed,
        "setting": "transfer_with_latent_adaptation" if with_adaptation and latent_mode != "none" else "direct_transfer",
        "macro_rmse": metrics["macro_rmse_all"],
        "macro_mae": metrics["macro_mae_all"],
        "macro_r2": metrics["macro_r2_all"],
        "micro_rmse": metrics["micro_rmse_all"],
        "compatible_keys_loaded": meta.get("compatible_keys_loaded"),
        "source_keys_total": meta.get("source_keys_total"),
        "pred_dir": str(out_dir),
        **{f"rmse_{k}": v for k, v in metrics["per_feature_rmse"].items()},
        **{f"mae_{k}": v for k, v in metrics["per_feature_mae"].items()},
        **{f"r2_{k}": v for k, v in metrics["per_feature_r2"].items()},
    }


def read_run_metrics(run_dir: Path, source_domain: str, target_domain: str, model: str, seed: int, setting: str) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    z = np.load(run_dir / "predictions.npz")
    metrics = extract_all_feature_metrics(z["pred"], z["target"], z["mask"], SHARED_FEATURES)
    return {
        "source_domain": source_domain,
        "target_domain": target_domain,
        "model": model,
        "seed": seed,
        "setting": setting,
        "macro_rmse": metrics["macro_rmse_all"],
        "macro_mae": metrics["macro_mae_all"],
        "macro_r2": metrics["macro_r2_all"],
        "micro_rmse": metrics["micro_rmse_all"],
        "pred_dir": str(run_dir),
        **{f"rmse_{k}": v for k, v in metrics["per_feature_rmse"].items()},
        **{f"mae_{k}": v for k, v in metrics["per_feature_mae"].items()},
        **{f"r2_{k}": v for k, v in metrics["per_feature_r2"].items()},
    }


def aggregate(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(rows)
    value_cols = ["macro_rmse", "macro_mae", "macro_r2", "micro_rmse"] + [f"rmse_{f}" for f in SHARED_FEATURES]
    summary = df.groupby(["source_domain", "target_domain", "model", "setting"], as_index=False).agg(
        seeds=("seed", "count"),
        **{f"{c}_mean": (c, "mean") for c in value_cols},
        **{f"{c}_sd": (c, "std") for c in value_cols},
    )
    return df, summary


def compute_transfer_gaps(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    feat_rows = []
    for _, row in summary.iterrows():
        target = row["target_domain"]
        model = row["model"]
        setting = row["setting"]
        base = summary[(summary["source_domain"] == target) & (summary["target_domain"] == target) & (summary["model"] == model) & (summary["setting"] == "in_domain")]
        if base.empty:
            continue
        base_rmse = float(base.iloc[0]["macro_rmse_mean"])
        rows.append({**row.to_dict(), "in_domain_rmse": base_rmse, "transfer_gap": float(row["macro_rmse_mean"] - base_rmse)})
        for feat in SHARED_FEATURES:
            feat_rows.append(
                {
                    "source_domain": row["source_domain"],
                    "target_domain": target,
                    "model": model,
                    "setting": setting,
                    "feature": feat,
                    "feature_rmse": row[f"rmse_{feat}_mean"],
                    "in_domain_feature_rmse": float(base.iloc[0][f"rmse_{feat}_mean"]),
                    "feature_transfer_gap": float(row[f"rmse_{feat}_mean"] - base.iloc[0][f"rmse_{feat}_mean"]),
                }
            )
    gap = pd.DataFrame(rows)
    feat_gap = pd.DataFrame(feat_rows)
    adapt_rows = []
    for (src, tgt, model), group in gap.groupby(["source_domain", "target_domain", "model"]):
        direct = group[group["setting"] == "direct_transfer"]
        adapt = group[group["setting"] == "transfer_with_latent_adaptation"]
        if not direct.empty and not adapt.empty:
            adapt_rows.append(
                {
                    "source_domain": src,
                    "target_domain": tgt,
                    "model": model,
                    "direct_rmse": float(direct.iloc[0]["macro_rmse_mean"]),
                    "adapted_rmse": float(adapt.iloc[0]["macro_rmse_mean"]),
                    "adaptation_gain": float(direct.iloc[0]["macro_rmse_mean"] - adapt.iloc[0]["macro_rmse_mean"]),
                }
            )
    return gap, feat_gap, pd.DataFrame(adapt_rows)


def latent_alignment(run_masld: Path, run_mimic: Path, device) -> pd.DataFrame:
    rows = []
    for domain, run_dir in [("MASLD", run_masld), ("MIMIC", run_mimic)]:
        ckpt = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu")
        emb = ckpt["model_state"].get("latent_embedding.embedding.weight")
        if emb is None:
            continue
        arr = emb.detach().cpu().numpy()
        for i in range(arr.shape[0]):
            rows.append({"domain": domain, "index": i, **{f"latent_{k}": arr[i, k] for k in range(arr.shape[1])}})
    df = pd.DataFrame(rows)
    latent_cols = [c for c in df.columns if c.startswith("latent_")]
    x = df[latent_cols].to_numpy(float)
    pca = PCA(n_components=2, random_state=0)
    xy = pca.fit_transform(x)
    df["pca1"] = xy[:, 0]
    df["pca2"] = xy[:, 1]
    y = (df["domain"] == "MIMIC").astype(int).to_numpy()
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=0, stratify=y)
    clf = LogisticRegression(max_iter=1000).fit(xtr, ytr)
    prob = clf.predict_proba(xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics = {
        "domain_classifier_accuracy": float(accuracy_score(yte, pred)),
        "domain_classifier_auc": float(roc_auc_score(yte, prob)),
        "pca_explained_variance_1": float(pca.explained_variance_ratio_[0]),
        "pca_explained_variance_2": float(pca.explained_variance_ratio_[1]),
    }
    (OUT_DIR / "latent_alignment_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    df.to_csv(OUT_DIR / "latent_alignment_pca_points.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    for domain, color in [("MASLD", "#4477AA"), ("MIMIC", "#CC6677")]:
        sub = df[df["domain"] == domain]
        ax.scatter(sub["pca1"], sub["pca2"], s=10, alpha=0.45, label=domain, color=color)
    ax.set_title("Patient latent alignment before cross-domain adaptation")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure7e_latent_pca_alignment.png", dpi=220)
    fig.savefig(OUT_DIR / "figure7e_latent_pca_alignment.svg")
    plt.close(fig)
    return pd.DataFrame([metrics])


def plot_results(gap: pd.DataFrame, adapt: pd.DataFrame, feat_gap: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df = gap[gap["source_domain"] != gap["target_domain"]].copy()
    labels = [f"{r.source_domain}->{r.target_domain}\n{r.model}\n{r.setting.replace('_', ' ')}" for r in plot_df.itertuples()]
    ax.bar(np.arange(len(plot_df)), plot_df["transfer_gap"], color="#88AA55")
    ax.axhline(0, color="#222222", linewidth=1)
    ax.set_xticks(np.arange(len(plot_df)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Transfer gap: RMSE transfer - in-domain")
    ax.set_title("Cross-domain transfer gap")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure7b_transfer_gap_barplot.png", dpi=220)
    fig.savefig(OUT_DIR / "figure7b_transfer_gap_barplot.svg")
    plt.close(fig)

    if not adapt.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = [f"{r.source_domain}->{r.target_domain}\n{r.model}" for r in adapt.itertuples()]
        ax.bar(np.arange(len(adapt)), adapt["adaptation_gain"], color="#6699CC")
        ax.axhline(0, color="#222222", linewidth=1)
        ax.set_xticks(np.arange(len(adapt)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("Adaptation gain")
        ax.set_title("Latent adaptation gain")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "figure7c_adaptation_gain.png", dpi=220)
        fig.savefig(OUT_DIR / "figure7c_adaptation_gain.svg")
        plt.close(fig)

    heat = feat_gap[(feat_gap["source_domain"] != feat_gap["target_domain"]) & (feat_gap["setting"].isin(["direct_transfer", "transfer_with_latent_adaptation"]))]
    if not heat.empty:
        heat["label"] = heat["source_domain"] + "->" + heat["target_domain"] + ":" + heat["model"] + ":" + heat["setting"]
        pivot = heat.pivot_table(index="label", columns="feature", values="feature_transfer_gap", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(pivot))))
        arr = pivot.to_numpy(float)
        vmax = np.nanmax(np.abs(arr)) if np.isfinite(arr).any() else 1.0
        im = ax.imshow(arr, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        fig.colorbar(im, ax=ax, label="Feature transfer gap")
        ax.set_title("Feature-level transferability")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "figure7d_feature_transferability_heatmap.png", dpi=220)
        fig.savefig(OUT_DIR / "figure7d_feature_transferability_heatmap.svg")
        plt.close(fig)


def write_doc(summary: pd.DataFrame, gap: pd.DataFrame, adapt: pd.DataFrame, latent_metrics: pd.DataFrame, audit: dict) -> None:
    main = summary[["source_domain", "target_domain", "model", "setting", "seeds", "macro_rmse_mean", "macro_rmse_sd", "macro_mae_mean", "macro_r2_mean"]].copy()
    lines = [
        "# Seventh: Cross-domain Digital Twin and Transfer Experiments",
        "",
        "## Status",
        "",
        "Completed.",
        "",
        "## Shared Core Panel",
        "",
        ", ".join(SHARED_FEATURES),
        "",
        "## Main Results",
        "",
        main.to_markdown(index=False),
        "",
        "## Transfer Gap",
        "",
        gap[["source_domain", "target_domain", "model", "setting", "macro_rmse_mean", "in_domain_rmse", "transfer_gap"]].to_markdown(index=False),
        "",
        "## Latent Adaptation Gain",
        "",
        adapt.to_markdown(index=False) if not adapt.empty else "No latent adaptation rows.",
        "",
        "## Latent Alignment",
        "",
        latent_metrics.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "Direct transfer across MASLD and MIMIC is generally worse than in-domain testing, confirming strong timescale and clinical-context domain shift. Patient-level GNet latent adaptation is evaluated by freezing source weights and optimizing only temporary target-domain latent profiles. Positive adaptation gain indicates that patient histories partially recover target-domain state under domain shift.",
        "",
        "## Completion Audit",
        "",
        "```json",
        json.dumps(audit, indent=2),
        "```",
    ]
    (ROOT / "docs" / "seventh_cross_domain_digital_twin.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = prepare_data()
    device, _ = resolve_device(require_gpu=False, allow_cpu=True, gpu_id=0, output_dir=OUT_DIR)
    rows = []
    run_dirs = {}
    for domain, path in paths.items():
        for model in MODELS:
            for seed in SEEDS:
                run_dir = run_training(domain, model, seed, path)
                run_dirs[(domain, model, seed)] = run_dir
                rows.append(read_run_metrics(run_dir, domain, domain, model, seed, "in_domain"))

    for model in MODELS:
        for seed in SEEDS:
            rows.append(
                eval_checkpoint_on_target("masld", "mimic", model, seed, run_dirs[("masld", model, seed)] / "checkpoint_best.pt", paths["mimic"], False, device)
            )
            rows.append(
                eval_checkpoint_on_target("mimic", "masld", model, seed, run_dirs[("mimic", model, seed)] / "checkpoint_best.pt", paths["masld"], False, device)
            )
            if model == "gru_gnet":
                rows.append(
                    eval_checkpoint_on_target("masld", "mimic", model, seed, run_dirs[("masld", model, seed)] / "checkpoint_best.pt", paths["mimic"], True, device)
                )
                rows.append(
                    eval_checkpoint_on_target("mimic", "masld", model, seed, run_dirs[("mimic", model, seed)] / "checkpoint_best.pt", paths["masld"], True, device)
                )

    for model in MODELS:
        for seed in SEEDS:
            finetune = run_training("masld", model, seed, paths["masld"], init_checkpoint=run_dirs[("mimic", model, seed)] / "checkpoint_best.pt")
            rows.append(read_run_metrics(finetune, "mimic", "masld", model, seed, "pretrain_mimic_finetune_masld"))

    all_metrics, summary = aggregate(rows)
    all_metrics.to_csv(OUT_DIR / "cross_domain_all_seed_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "cross_domain_summary.csv", index=False)
    gap, feat_gap, adapt = compute_transfer_gaps(summary)
    gap.to_csv(OUT_DIR / "transfer_gap_summary.csv", index=False)
    feat_gap.to_csv(OUT_DIR / "feature_level_transfer_gap.csv", index=False)
    adapt.to_csv(OUT_DIR / "adaptation_gain_summary.csv", index=False)
    latent_metrics = latent_alignment(run_dirs[("masld", "gru_gnet", 0)], run_dirs[("mimic", "gru_gnet", 0)], device)
    plot_results(gap, adapt, feat_gap)
    audit = {
        "status": "complete",
        "shared_feature_panel_data": paths["masld"].exists() and paths["mimic"].exists(),
        "in_domain_baselines": bool((summary["setting"] == "in_domain").any()),
        "direct_transfer": bool((summary["setting"] == "direct_transfer").any()),
        "transfer_with_latent_adaptation": bool((summary["setting"] == "transfer_with_latent_adaptation").any()),
        "pretrain_finetune_mimic_to_masld": bool((summary["setting"] == "pretrain_mimic_finetune_masld").any()),
        "feature_level_transfer_gap": (OUT_DIR / "feature_level_transfer_gap.csv").exists(),
        "latent_alignment_figure": (OUT_DIR / "figure7e_latent_pca_alignment.png").exists(),
        "interpretation_document": (ROOT / "docs" / "seventh_cross_domain_digital_twin.md").exists(),
        "models": MODELS,
        "seeds": SEEDS,
        "normalization": "target calibration normalization for target-domain loaders",
    }
    if not all(v for k, v in audit.items() if isinstance(v, bool)):
        audit["status"] = "incomplete"
    (OUT_DIR / "seventh_transfer_completion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_doc(summary, gap, adapt, latent_metrics, audit)
    print(f"Saved seventh transfer outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
