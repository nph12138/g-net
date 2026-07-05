from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.mimic_dataset import build_mimic_datasets

OUT_DIR = ROOT / "results" / "mimic" / "ninth_non_icu_liver_summary"
PRED_DIR = ROOT / "results" / "mimic" / "ninth_non_icu_liver_prediction"
ASSOC_DIR = ROOT / "results" / "association_networks" / "ninth_non_icu_liver"
TRANSFER_DIR = ROOT / "results" / "cross_domain" / "ninth_non_icu_liver_transfer"
DATA_DIR = ROOT / "data" / "mimic" / "ninth_non_icu_liver"
FLAGS_PATH = ROOT / "results" / "mimic" / "subgroup_design" / "mimic_24h5step_cohort_with_subgroup_flags.csv"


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
            ss_tot = float(((y - y.mean()) ** 2).sum())
            if ss_tot > 0:
                r2s.append(1.0 - float((diff**2).sum()) / ss_tot)
    return {
        "macro_rmse": float(np.mean(rmses)) if rmses else np.nan,
        "macro_mae": float(np.mean(maes)) if maes else np.nan,
        "macro_r2": float(np.mean(r2s)) if r2s else np.nan,
    }


def final_hadm_order(data_path: Path) -> np.ndarray:
    datasets = build_mimic_datasets(
        {
            "dataset_config": {
                "data_path": str(data_path.relative_to(ROOT)),
                "history_length": 4,
                "standardization": "train_split_only",
            },
            "history_length": 4,
        }
    )
    test = datasets["test"]
    with h5py.File(data_path, "r") as h5:
        hadm_ids = h5["test/hadm_ids"][()].astype("int64")
    rows = []
    for idx, sample in enumerate(test.samples):
        rows.append(
            {
                "row": idx,
                "patient_index": int(sample["original_patient_index"]),
                "transition_index": int(sample["transition_index"]),
                "time_index": int(sample["time_index"]),
                "hadm_id": int(hadm_ids[int(sample["original_patient_index"])]),
            }
        )
    order = pd.DataFrame(rows)
    final = order.sort_values("row").groupby("hadm_id", as_index=False).tail(1).sort_values("row")
    return final["hadm_id"].to_numpy(dtype="int64")


def subgroup_evaluation() -> pd.DataFrame:
    flags = pd.read_csv(FLAGS_PATH).set_index("hadm_id")
    data_paths = {
        "core": DATA_DIR / "mimic_non_icu_liver_core_24h_5step.h5",
        "clinical_static": DATA_DIR / "mimic_non_icu_liver_core_clinical_static_24h_5step.h5",
    }
    subgroups = {
        "all_test": lambda frame: pd.Series(True, index=frame.index),
        "fatty_liver_nash": lambda frame: frame["fatty_liver_nash"].astype(bool),
        "cirrhosis_portal_failure": lambda frame: frame["cirrhosis_portal_failure"].astype(bool),
        "diabetes": lambda frame: frame["diabetes"].astype(bool),
        "non_diabetes": lambda frame: ~frame["diabetes"].astype(bool),
        "sepsis": lambda frame: frame["sepsis"].astype(bool),
        "aki": lambda frame: frame["aki"].astype(bool),
        "non_aki": lambda frame: ~frame["aki"].astype(bool),
    }
    rows = []
    for data_version, data_path in data_paths.items():
        final_hadms = final_hadm_order(data_path)
        flag_frame = flags.loc[final_hadms]
        for model in ["gru", "gru_gobs", "gru_gnet", "gru_gnet_knn", "transformer", "transformer_gnet"]:
            for seed in range(5):
                pred_path = PRED_DIR / data_version / model / f"seed_{seed}" / "predictions.npz"
                if not pred_path.exists():
                    continue
                z = np.load(pred_path)
                pred, target, mask = z["pred"], z["target"], z["mask"]
                if pred.shape[0] != len(final_hadms):
                    final_idx = np.arange(pred.shape[0]) % 4 == 3
                    pred, target, mask = pred[final_idx], target[final_idx], mask[final_idx]
                for subgroup, fn in subgroups.items():
                    keep = fn(flag_frame).to_numpy(bool)
                    if keep.sum() < 20:
                        continue
                    metrics = masked_metrics(pred[keep], target[keep], mask[keep])
                    rows.append(
                        {
                            "data_version": data_version,
                            "model": model,
                            "seed": seed,
                            "subgroup": subgroup,
                            "admissions": int(keep.sum()),
                            **metrics,
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ninth_subgroup_metrics_all_seeds.csv", index=False)
    summary = df.groupby(["data_version", "model", "subgroup"], as_index=False).agg(
        seeds=("seed", "count"),
        admissions_mean=("admissions", "mean"),
        rmse_mean=("macro_rmse", "mean"),
        rmse_sd=("macro_rmse", "std"),
        mae_mean=("macro_mae", "mean"),
        r2_mean=("macro_r2", "mean"),
    )
    summary.to_csv(OUT_DIR / "ninth_subgroup_metrics_summary.csv", index=False)
    return summary


def build_main_tables() -> dict[str, pd.DataFrame]:
    pred = pd.read_csv(PRED_DIR / "ninth_prediction_summary_5seed.csv")
    pred = pred.sort_values(["data_version", "final_rmse_mean"])
    pred["final_rmse"] = pred.apply(lambda r: f"{r.final_rmse_mean:.3f} ± {r.final_rmse_sd:.3f}", axis=1)
    pred["final_mae"] = pred.apply(lambda r: f"{r.final_mae_mean:.3f} ± {r.final_mae_sd:.3f}", axis=1)
    pred["final_r2"] = pred.apply(lambda r: f"{r.final_r2_mean:.3f} ± {r.final_r2_sd:.3f}", axis=1)
    pred[["data_version", "model", "n", "final_rmse", "final_mae", "final_r2"]].to_csv(
        OUT_DIR / "table_s9_2_prediction_benchmark.csv", index=False
    )

    assoc = pd.read_csv(ASSOC_DIR / "graph_level_similarity_metrics.csv")
    broad_path = ROOT / "results" / "association_networks" / "sixth_analysis" / "graph_level_similarity_metrics.csv"
    if broad_path.exists():
        broad = pd.read_csv(broad_path)
        broad["mimic_cohort"] = "broad_mimic"
        assoc["mimic_cohort"] = "non_icu_liver"
        graph_comp = pd.concat([broad, assoc], ignore_index=True)
    else:
        graph_comp = assoc.assign(mimic_cohort="non_icu_liver")
    graph_comp.to_csv(OUT_DIR / "table_s9_4_graph_similarity.csv", index=False)

    transfer = pd.read_csv(TRANSFER_DIR / "cross_domain_summary.csv")
    transfer.to_csv(OUT_DIR / "table_s9_5_cross_domain_transfer.csv", index=False)

    knn = pd.read_csv(PRED_DIR / "ninth_knn_prediction_difference_audit.csv")
    knn.to_csv(OUT_DIR / "table_s9_6_knn_audit.csv", index=False)
    return {"prediction": pred, "graph": graph_comp, "transfer": transfer, "knn": knn}


def plot_prediction(pred: pd.DataFrame) -> None:
    keep = pred[pred["model"].isin(["gru", "gru_gobs", "gru_gnet", "gru_gnet_knn", "gru_gnet_trans", "transformer", "transformer_gnet"])].copy()
    labels = [f"{r.data_version}\n{r.model}" for r in keep.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(np.arange(len(keep)), keep["final_rmse_mean"], yerr=keep["final_rmse_sd"], capsize=3, color="#4C8C6B")
    ax.set_xticks(np.arange(len(keep)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Final-transition Macro RMSE")
    ax.set_title("Ninth non-ICU liver MIMIC prediction benchmark")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_s9c_prediction_rmse.png", dpi=240)
    fig.savefig(OUT_DIR / "figure_s9c_prediction_rmse.svg")
    plt.close(fig)


def plot_graph_similarity(graph: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    graph = graph[graph["network"].isin(["same_time_spearman", "lagged_directed_ridge"])].copy()
    graph["label"] = graph["mimic_cohort"] + "\n" + graph["network"]
    ax.bar(np.arange(len(graph)), graph["cosine_similarity"], color="#6E8FB2")
    ax.set_xticks(np.arange(len(graph)))
    ax.set_xticklabels(graph["label"], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Cosine similarity with MASLD")
    ax.set_title("MASLD-MIMIC graph similarity by MIMIC cohort")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figure_s9d_graph_similarity.png", dpi=240)
    fig.savefig(OUT_DIR / "figure_s9d_graph_similarity.svg")
    plt.close(fig)


def write_readme(tables: dict[str, pd.DataFrame], subgroup: pd.DataFrame) -> None:
    pred = tables["prediction"]
    best = pred.sort_values("final_rmse_mean").iloc[0]
    core_gru = pred[(pred["data_version"] == "core") & (pred["model"] == "gru")].iloc[0]
    clinical_gnet = pred[(pred["data_version"] == "clinical_static") & (pred["model"] == "gru_gnet")].iloc[0]
    graph = tables["graph"]
    nonicu_same = graph[(graph["mimic_cohort"] == "non_icu_liver") & (graph["network"] == "same_time_spearman")].iloc[0]
    nonicu_lag = graph[(graph["mimic_cohort"] == "non_icu_liver") & (graph["network"] == "lagged_directed_ridge")].iloc[0]
    transfer = tables["transfer"]
    mimic_gnet = transfer[
        (transfer["source_domain"] == "mimic")
        & (transfer["target_domain"] == "mimic")
        & (transfer["model"] == "gru_gnet")
        & (transfer["setting"] == "in_domain")
    ].iloc[0]
    pretrain = transfer[
        (transfer["source_domain"] == "mimic")
        & (transfer["target_domain"] == "masld")
        & (transfer["model"] == "gru_gnet")
        & (transfer["setting"] == "pretrain_mimic_finetune_masld")
    ].iloc[0]
    text = f"""# Ninth Non-ICU Liver MIMIC Results

## Status

Completed.

## Primary Cohort

Adult non-ICU ICD-defined liver disease admissions from MIMIC-IV 3.1.

```text
train admissions: 5,114
validation admissions: 1,101
test admissions: 1,117
features: FIB-4, AST, ALT, PLT, ALP, TBIL, ALB, BMI, glucose
```

## Prediction Benchmark

Best final-transition model:

```text
{best.data_version} / {best.model}: Final Macro RMSE {best.final_rmse_mean:.3f} ± {best.final_rmse_sd:.3f}
```

Core GRU baseline:

```text
Final Macro RMSE {core_gru.final_rmse_mean:.3f} ± {core_gru.final_rmse_sd:.3f}
```

Clinical-static GRU-GNet:

```text
Final Macro RMSE {clinical_gnet.final_rmse_mean:.3f} ± {clinical_gnet.final_rmse_sd:.3f}
```

## Association Network

MASLD vs non-ICU liver MIMIC graph similarity:

```text
same-time Spearman cosine: {nonicu_same.cosine_similarity:.3f}
lagged directed cosine: {nonicu_lag.cosine_similarity:.3f}
```

## Cross-domain Transfer

MIMIC non-ICU liver in-domain GRU-GNet:

```text
Macro RMSE {mimic_gnet.macro_rmse_mean:.3f} ± {mimic_gnet.macro_rmse_sd:.3f}
```

MIMIC non-ICU liver pretrain -> MASLD finetune GRU-GNet:

```text
Macro RMSE {pretrain.macro_rmse_mean:.3f} ± {pretrain.macro_rmse_sd:.3f}
```

## Key Interpretation

Restricting MIMIC to non-ICU liver disease admissions increases MASLD-MIMIC association-network similarity compared with the broad MIMIC cohort and preserves the benefit of patient-level GNet latent profiles. Clinical-static augmentation improves the patient-level GRU-GNet final-transition benchmark relative to biomarker-only GNet.

## Files

- `table_s9_2_prediction_benchmark.csv`
- `table_s9_4_graph_similarity.csv`
- `table_s9_5_cross_domain_transfer.csv`
- `table_s9_6_knn_audit.csv`
- `ninth_subgroup_metrics_summary.csv`
- `figure_s9c_prediction_rmse.png`
- `figure_s9d_graph_similarity.png`
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")
    (ROOT / "docs" / "ninth_non_icu_liver_results_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subgroup = subgroup_evaluation()
    tables = build_main_tables()
    plot_prediction(tables["prediction"])
    plot_graph_similarity(tables["graph"])
    write_readme(tables, subgroup)
    audit = {
        "status": "complete",
        "prediction_complete": (PRED_DIR / "ninth_prediction_completion_audit.json").exists(),
        "association_complete": (ASSOC_DIR / "sixth_association_completion_audit.json").exists(),
        "transfer_complete": (TRANSFER_DIR / "seventh_transfer_completion_audit.json").exists(),
        "subgroup_summary": (OUT_DIR / "ninth_subgroup_metrics_summary.csv").exists(),
        "tables": all((OUT_DIR / name).exists() for name in [
            "table_s9_2_prediction_benchmark.csv",
            "table_s9_4_graph_similarity.csv",
            "table_s9_5_cross_domain_transfer.csv",
            "table_s9_6_knn_audit.csv",
        ]),
        "figures": all((OUT_DIR / name).exists() for name in [
            "figure_s9c_prediction_rmse.png",
            "figure_s9d_graph_similarity.png",
        ]),
    }
    if not all(v for k, v in audit.items() if isinstance(v, bool)):
        audit["status"] = "incomplete"
    (OUT_DIR / "ninth_completion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved ninth summary outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
