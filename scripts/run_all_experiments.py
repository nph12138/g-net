#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.gpu import get_gpu_info
from src.utils.io import utc_now
from src.utils.registry import classify_run_dir, write_registry


PLAN_MODELS = {
    "dry_run": ["mlp", "rnn", "gru", "transformer", "mlp_gnet", "rnn_gnet", "gru_gnet", "transformer_gnet"],
    "main": ["locf", "mlp", "rnn", "gru", "transformer", "mlp_gobs", "mlp_gnet", "mlp_gnet_adapt", "rnn_gobs", "rnn_gnet", "rnn_gnet_adapt", "gru_gobs", "gru_gnet", "gru_gnet_adapt", "transformer_gobs", "transformer_gnet", "transformer_gnet_adapt"],
    "ablation_g_profile": ["mlp", "mlp_gobs", "mlp_glatent", "mlp_gnet", "mlp_gnet_adapt", "gru", "gru_gobs", "gru_glatent", "gru_gnet", "gru_gnet_adapt", "transformer", "transformer_gobs", "transformer_glatent", "transformer_gnet", "transformer_gnet_adapt"],
    "ablation_adaptation": ["gru_gnet", "gru_gnet_adapt", "transformer_gnet", "transformer_gnet_adapt"],
    "multistep": ["gru", "gru_gnet", "transformer", "transformer_gnet"],
    "risk": ["gru_gnet", "transformer_gnet"],
    "transition_base": ["locf", "mlp", "rnn", "gru", "transformer"],
    "transition_gobs": ["mlp_gobs", "rnn_gobs", "gru_gobs", "transformer_gobs"],
    "transition_gnet_patient": ["mlp_gnet", "rnn_gnet", "gru_gnet", "transformer_gnet"],
    "transition_gnet_patient_knn": ["mlp_gnet_knn", "rnn_gnet_knn", "gru_gnet_knn", "transformer_gnet_knn"],
    "transition_gnet_transition": ["mlp_gnet_trans", "rnn_gnet_trans", "gru_gnet_trans", "transformer_gnet_trans"],
    "transition_gnet_transition_knn": ["mlp_gnet_trans_knn", "rnn_gnet_trans_knn", "gru_gnet_trans_knn", "transformer_gnet_trans_knn"],
    "transition_main": ["locf", "mlp", "rnn", "gru", "transformer", "mlp_gobs", "rnn_gobs", "gru_gobs", "transformer_gobs", "mlp_gnet", "rnn_gnet", "gru_gnet", "transformer_gnet", "mlp_gnet_trans", "rnn_gnet_trans", "gru_gnet_trans", "transformer_gnet_trans"],
    "transition_ablation": ["mlp", "rnn", "gru", "transformer", "mlp_gobs", "rnn_gobs", "gru_gobs", "transformer_gobs", "mlp_gnet", "rnn_gnet", "gru_gnet", "transformer_gnet", "mlp_gnet_trans", "rnn_gnet_trans", "gru_gnet_trans", "transformer_gnet_trans", "mlp_gnet_knn", "rnn_gnet_knn", "gru_gnet_knn", "transformer_gnet_knn", "mlp_gnet_trans_knn", "rnn_gnet_trans_knn", "gru_gnet_trans_knn", "transformer_gnet_trans_knn"],
}

TRANSITION_PLANS = {
    "transition_base",
    "transition_gobs",
    "transition_gnet_patient",
    "transition_gnet_patient_knn",
    "transition_gnet_transition",
    "transition_gnet_transition_knn",
    "transition_main",
    "transition_ablation",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run g-net experiment plans with resumable status checks.")
    parser.add_argument("--dataset", choices=["masld", "mimic", "all"], required=True)
    parser.add_argument("--plan", choices=["dry_run", "main", "ablation", "ablation_g_profile", "ablation_adaptation", "multistep", "risk", "transition_base", "transition_gobs", "transition_gnet_patient", "transition_gnet_patient_knn", "transition_gnet_transition", "transition_gnet_transition_knn", "transition_main", "transition_ablation", "all"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--require-gpu", action="store_true", default=False)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--only-models", nargs="*", default=None)
    parser.add_argument("--exclude-models", nargs="*", default=[])
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--dry-run-only", action="store_true")
    parser.add_argument("--overwrite-failed", action="store_true")
    parser.add_argument("--overwrite-completed", action="store_true")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--experiment-root", type=Path, default=ROOT / "results")
    parser.add_argument("--no-synthetic-fallback", action="store_true", default=False)
    parser.add_argument("--allow-synthetic-fallback", action="store_true", default=False)
    return parser.parse_args()


def expand_plan(plan: str) -> list[str]:
    if plan == "ablation":
        plan = "ablation_g_profile"
    if plan == "all":
        models = []
        for key in ["main", "ablation_g_profile", "ablation_adaptation", "multistep", "risk", "transition_base", "transition_gobs", "transition_gnet_patient", "transition_gnet_patient_knn", "transition_gnet_transition", "transition_gnet_transition_knn", "transition_main", "transition_ablation"]:
            models.extend(PLAN_MODELS[key])
        return sorted(set(models))
    return PLAN_MODELS[plan]


def resolve_output_group(plan_name: str) -> str:
    return "main" if plan_name in TRANSITION_PLANS else plan_name


def main() -> int:
    args = parse_args()
    datasets = ["masld", "mimic"] if args.dataset == "all" else [args.dataset]
    plan_name = "ablation_g_profile" if args.plan == "ablation" else args.plan
    output_group = resolve_output_group(plan_name)
    models = expand_plan(args.plan)
    if args.only_models:
        models = [m for m in models if m in set(args.only_models)]
    models = [m for m in models if m not in set(args.exclude_models)]
    rows = []
    failed = []
    launched = 0
    stamp = utc_now().replace("-", "").replace(":", "").replace("T", "_").replace("Z", "")
    gpu_info = get_gpu_info()
    for dataset in datasets:
        for model in models:
            for seed in args.seeds:
                if args.max_runs is not None and launched >= args.max_runs:
                    break
                out = args.experiment_root / dataset / output_group / model / f"seed_{seed}"
                status = classify_run_dir(out)
                command = [
                    sys.executable,
                    str(ROOT / "scripts" / "run_experiment.py"),
                    "--dataset",
                    dataset,
                    "--experiment-group",
                    plan_name,
                    "--model-name",
                    model,
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(out),
                ]
                if args.require_gpu and not args.allow_cpu:
                    command.append("--require-gpu")
                if args.allow_cpu:
                    command.append("--allow-cpu")
                if args.gpu_id is not None:
                    command.extend(["--gpu-id", str(args.gpu_id)])
                if args.no_synthetic_fallback:
                    command.append("--no-synthetic-fallback")
                if args.allow_synthetic_fallback:
                    command.append("--allow-synthetic-fallback")
                if args.dry_run_only or args.plan == "dry_run":
                    command.extend(["--dry-run", "--epochs", "1", "--max-train-batches", "2", "--max-val-batches", "1", "--max-test-batches", "1"])
                action = "run"
                if status == "completed" and args.skip_completed and not args.overwrite_completed:
                    action = "skipped_completed"
                elif status == "failed" and not args.overwrite_failed:
                    action = "skipped_failed"
                elif status == "running":
                    action = "skipped_running"
                elif status == "stale_running" and not args.resume:
                    action = "skipped_stale_running"
                if action.startswith("skipped"):
                    rows.append({"dataset": dataset, "experiment_group": plan_name, "model_name": model, "seed": seed, "output_dir": str(out), "status": action, "command": " ".join(command), "gpu_info": gpu_info, "metrics_path": str(out / "metrics.json")})
                    continue
                if args.overwrite_completed and status == "completed":
                    shutil.rmtree(out)
                started = utc_now()
                proc = subprocess.run(command, cwd=ROOT)
                finished = utc_now()
                final_status = classify_run_dir(out)
                row = {"dataset": dataset, "experiment_group": plan_name, "model_name": model, "seed": seed, "output_dir": str(out), "status": final_status, "started_at": started, "finished_at": finished, "command": " ".join(command), "gpu_info": gpu_info, "metrics_path": str(out / "metrics.json"), "error": "" if proc.returncode == 0 else f"exit_code={proc.returncode}"}
                rows.append(row)
                launched += 1
                if proc.returncode != 0:
                    failed.append(row)
    registry = args.experiment_root / f"run_registry_{stamp}.csv"
    latest = args.experiment_root / "run_registry_latest.csv"
    write_registry(registry, rows)
    write_registry(latest, rows)
    if failed:
        print("Failed runs summary:")
        for row in failed:
            rerun = row["command"]
            print(f"{row['dataset']} {row['model_name']} seed={row['seed']} -> {row['error']}")
            print(f"rerun: {rerun} --overwrite-failed")
        return 1
    print(f"Registry written to {registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
