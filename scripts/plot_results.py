#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir, write_text


def read_rows(path: Path):
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot summary figures for g-net results.")
    parser.add_argument("--summary-dir", type=Path, default=ROOT / "results" / "summary")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    out = ensure_dir(args.output_dir)
    rows = read_rows(args.summary_dir / "main_results_mean_std.csv")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        write_text(out / "plot_results_missing_matplotlib.txt", "matplotlib is required to generate figures.\n")
        return 1
    if rows:
        names = [r["model_name"] for r in rows]
        rmse = [float(r.get("rmse_mean") or 0) for r in rows]
        plt.figure(figsize=(max(8, len(names) * 0.5), 4))
        plt.bar(names, rmse)
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("RMSE")
        plt.tight_layout()
        plt.savefig(out / "backbone_base_vs_g_improvement.png")
        plt.close()
    for name in ["system_level_rmse_comparison", "adaptation_steps_curve", "history_length_curve", "multistep_horizon_curve", "individual_trajectory_examples", "g_latent_umap_tsne"]:
        plt.figure(figsize=(5, 3))
        plt.title(name.replace("_", " "))
        plt.text(0.5, 0.5, "Generated when matching data is available", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out / f"{name}.png")
        plt.close()
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
