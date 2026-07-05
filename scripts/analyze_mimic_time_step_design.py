from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "mimic"
OUT_DIR = PROJECT_ROOT / "results" / "mimic" / "time_step_design"


DATASETS = {
    "12h_5step": DATA_DIR / "mimic_masld_like_12h_5step.h5",
    "24h_5step": DATA_DIR / "mimic_masld_like_24h_5step.h5",
    "48h_3step": DATA_DIR / "mimic_masld_like_48h_3step.h5",
}


def decode_names(values) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def load_summary(stem: str) -> dict:
    with (DATA_DIR / f"mimic_masld_like_{stem}.summary.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_sample_summary() -> pd.DataFrame:
    rows = []
    for stem, h5_path in DATASETS.items():
        summary = load_summary(stem)
        row = {
            "dataset": stem,
            "bin_hours": summary["bin_hours"],
            "num_steps": summary["num_steps"],
            "max_hours": summary["max_hours"],
            "candidate_admissions_with_any_selected_lab": summary["candidate_admissions_with_any_selected_lab"],
            "included_admissions": summary["included_admissions"],
            "included_subjects": summary["included_subjects"],
            "min_core_features_per_bin": summary["min_core_features_per_bin"],
            "min_core_bins": summary["min_core_bins"],
        }
        for split in summary["splits"]:
            prefix = split["split"]
            row[f"{prefix}_subjects"] = split["subjects"]
            row[f"{prefix}_admissions"] = split["admissions"]
            row[f"{prefix}_hospital_mortality"] = split["hospital_mortality"]
            row[f"{prefix}_age_mean"] = split["age_mean"]
            row[f"{prefix}_bmi_observed_admissions"] = split["bmi_observed_admissions"]
        with h5py.File(h5_path, "r") as h5:
            row["feature_dim"] = int(h5["train/prev_outputs"].shape[-1])
            row["static_dim"] = int(h5["train/static_features"].shape[-1])
            for split in ["train", "val", "test"]:
                active = h5[f"{split}/active_entries"][()]
                row[f"{split}_active_steps_min"] = float(active.sum(axis=(1, 2)).min())
                row[f"{split}_active_steps_max"] = float(active.sum(axis=(1, 2)).max())
        rows.append(row)
    return pd.DataFrame(rows)


def compute_missingness(stem: str, h5_path: Path) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as h5:
        features = decode_names(h5["meta/feature_names"][()])
        masks = []
        for split in ["train", "val", "test"]:
            masks.append(h5[f"{split}/target_mask"][()].astype(bool))
    mask = np.concatenate(masks, axis=0)
    missing = 1.0 - mask.mean(axis=0)
    rows = []
    for time_bin in range(missing.shape[0]):
        for feat_idx, feature in enumerate(features):
            rows.append(
                {
                    "dataset": stem,
                    "time_bin": time_bin,
                    "feature": feature,
                    "missing_fraction": float(missing[time_bin, feat_idx]),
                    "observed_fraction": float(1.0 - missing[time_bin, feat_idx]),
                }
            )
    return pd.DataFrame(rows)


def plot_heatmap(stem: str, missing_df: pd.DataFrame) -> None:
    pivot = missing_df.pivot(index="feature", columns="time_bin", values="missing_fraction")
    fig_width = max(6.5, 1.1 * pivot.shape[1] + 4)
    fig_height = max(6.0, 0.36 * pivot.shape[0] + 2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", vmin=0.0, vmax=1.0, cmap="magma_r")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels([f"bin {int(x) + 1}" for x in pivot.columns])
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    ax.set_title(f"MIMIC MASLD-like missingness heatmap ({stem})")
    ax.set_xlabel("Time bin")
    ax.set_ylabel("Feature")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Missing fraction")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iat[i, j]
            color = "white" if value > 0.65 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"missingness_heatmap_{stem}.png", dpi=220)
    fig.savefig(OUT_DIR / f"missingness_heatmap_{stem}.svg")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_summary = build_sample_summary()
    sample_summary.to_csv(OUT_DIR / "time_window_sample_size_summary.csv", index=False)

    all_missingness = []
    for stem, h5_path in DATASETS.items():
        missing_df = compute_missingness(stem, h5_path)
        missing_df.to_csv(OUT_DIR / f"missingness_by_feature_timebin_{stem}.csv", index=False)
        plot_heatmap(stem, missing_df)
        all_missingness.append(missing_df)

    pd.concat(all_missingness, ignore_index=True).to_csv(
        OUT_DIR / "missingness_by_feature_timebin_all_windows.csv",
        index=False,
    )

    readme = """# MIMIC Time-step Design Outputs

This directory contains the completed outputs for the MIMIC time-step design
module.

Files:

- `time_window_sample_size_summary.csv`: strict modeling-cohort sample sizes for
  12h x 5 steps, 24h x 5 steps, and 48h x 3 steps.
- `missingness_by_feature_timebin_<window>.csv`: feature-by-time-bin missingness
  for each window.
- `missingness_heatmap_<window>.png` and `.svg`: heatmap figures for the paper or
  supplement.

Primary setting selected for the main experiment:

```text
24h x 5 steps: day1, day2, day3, day4 -> day5
```
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Saved outputs to {OUT_DIR}")
    print(sample_summary.to_string(index=False))


if __name__ == "__main__":
    main()
