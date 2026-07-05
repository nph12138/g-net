#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train_one_run
from src.utils.config import load_yaml


TRANSITION_EXPERIMENT_GROUPS = {
    "transition_base",
    "transition_gobs",
    "transition_gnet_patient",
    "transition_gnet_patient_knn",
    "transition_gnet_transition",
    "transition_gnet_transition_knn",
    "transition_main",
    "transition_ablation",
}


def resolve_output_experiment_group(experiment_group: str) -> str:
    return "main" if experiment_group in TRANSITION_EXPERIMENT_GROUPS else experiment_group


def parse_args():
    parser = argparse.ArgumentParser(description="Run one g-net longitudinal prediction experiment.")
    parser.add_argument("--dataset", choices=["masld", "mimic"], required=True)
    parser.add_argument("--experiment-group", default="main")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--history-length", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--require-gpu", action="store_true", default=False)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--legacy-dataset", action="store_true", help="Use the deprecated fixed-window MASLD dataset path")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-synthetic-fallback", action="store_true", default=False)
    parser.add_argument("--allow-synthetic-fallback", action="store_true", default=False)
    parser.add_argument("--adaptation-steps", type=int, default=20)
    parser.add_argument("--latent-init", choices=["zero", "train_mean", "random_normal"], default="zero")
    parser.add_argument("--overwrite-completed", action="store_true", help="Delete existing completed run directory before starting")
    parser.add_argument("--overwrite-failed", action="store_true", help="Delete existing failed run directory before starting")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_config_path = ROOT / "config" / "dataset" / f"{args.dataset}.yaml"
    dataset_config = load_yaml(dataset_config_path) if dataset_config_path.exists() else {}
    configured_history = dataset_config.get("history_length")
    if configured_history is None and isinstance(dataset_config.get("dataset"), dict):
        configured_history = dataset_config["dataset"].get("history_length")
    history_length = args.history_length if args.history_length is not None else int(configured_history or 4)
    output_group = resolve_output_experiment_group(args.experiment_group)
    output_dir = args.output_dir or ROOT / "results" / args.dataset / output_group / args.model_name / f"seed_{args.seed}"
    status_path = output_dir / "status.json"
    if output_dir.exists() and status_path.exists():
        import json
        with status_path.open() as f:
            status = json.load(f).get("status", "")
        if status == "completed" and args.overwrite_completed:
            import shutil
            shutil.rmtree(output_dir)
            print(f"Removed existing completed run: {output_dir}")
        elif status == "failed" and args.overwrite_failed:
            import shutil
            shutil.rmtree(output_dir)
            print(f"Removed existing failed run: {output_dir}")
    config = {
        "dataset": args.dataset,
        "dataset_config": dataset_config,
        "experiment_group": args.experiment_group,
        "output_experiment_group": output_group,
        "model_name": args.model_name,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "history_length": history_length,
        "horizon": args.horizon,
        "require_gpu": args.require_gpu and not args.allow_cpu,
        "allow_cpu": args.allow_cpu,
        "gpu_id": args.gpu_id,
        "legacy_dataset": bool(args.legacy_dataset),
        "use_transition_dataset": bool(args.dataset == "masld" and not args.legacy_dataset),
        "output_dir": str(output_dir),
        "dry_run": args.dry_run,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "max_test_batches": args.max_test_batches,
        "max_samples": args.max_samples,
        "no_synthetic_fallback": args.no_synthetic_fallback,
        "allow_synthetic_fallback": args.allow_synthetic_fallback,
        "adaptation_steps": args.adaptation_steps,
        "latent_init": args.latent_init,
    }
    train_one_run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
