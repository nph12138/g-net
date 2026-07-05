#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir, read_json
from src.utils.registry import classify_run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize completed g-net results.")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    summary_dir = ensure_dir(args.results_root / "summary")
    rows, failed, incomplete, feature_rows, system_rows = [], [], [], [], []
    for status_path in args.results_root.rglob("status.json"):
        run_dir = status_path.parent
        if "legacy_archive" in str(run_dir):
            continue
        status = classify_run_dir(run_dir)
        parts = run_dir.relative_to(args.results_root).parts
        if len(parts) < 4:
            continue
        dataset, group, model, seed_dir = parts[:4]
        row = {"dataset": dataset, "experiment_group": group, "model_name": model, "seed": seed_dir.replace("seed_", ""), "output_dir": str(run_dir), "status": status}
        metrics_path = run_dir / "metrics.json"
        if status == "completed" and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            row.update(metrics.get("overall", {}))
            rows.append(row)
            for feature, vals in metrics.get("by_feature", {}).items():
                feature_rows.append(row | {"feature": feature, **vals})
            for system, vals in metrics.get("by_system", {}).items():
                system_rows.append(row | {"system": system, **vals})
        elif status == "failed":
            failed.append(row | read_json(status_path, default={}))
        else:
            incomplete.append(row)
    def write_csv(path: Path, data: list[dict]):
        if not data:
            path.write_text("", encoding="utf-8")
            return
        fields = sorted({k for row in data for k in row})
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    write_csv(summary_dir / "main_results.csv", rows)
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["experiment_group"], row["model_name"])
        grouped.setdefault(key, []).append(row)
    mean_rows = []
    for (dataset, group, model), group_rows in grouped.items():
        out = {"dataset": dataset, "experiment_group": group, "model_name": model}
        for metric in ["rmse", "mae", "nrmse"]:
            vals = [float(r[metric]) for r in group_rows if metric in r]
            if vals:
                out[f"{metric}_mean"] = sum(vals) / len(vals)
                out[f"{metric}_std"] = 0.0 if len(vals) == 1 else (sum((v - out[f"{metric}_mean"]) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        mean_rows.append(out)
    write_csv(summary_dir / "main_results_mean_std.csv", mean_rows)
    write_csv(summary_dir / "feature_metrics_all.csv", feature_rows)
    write_csv(summary_dir / "system_metrics_all.csv", system_rows)
    write_csv(summary_dir / "failed_runs.csv", failed)
    write_csv(summary_dir / "incomplete_runs.csv", incomplete)
    print(summary_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

