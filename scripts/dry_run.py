#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.gpu import print_gpu_info, resolve_device
from src.utils.io import ensure_dir, write_json, write_status


def parse_args():
    parser = argparse.ArgumentParser(description="GPU-first dry-run for g-net models.")
    parser.add_argument("--dataset", choices=["masld", "mimic"], default="masld")
    parser.add_argument("--models", nargs="+", default=["mlp", "rnn", "gru", "transformer", "mlp_gnet", "rnn_gnet", "gru_gnet", "transformer_gnet"])
    parser.add_argument("--require-gpu", action="store_true", default=False)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=2)
    parser.add_argument("--max-val-batches", type=int, default=1)
    parser.add_argument("--max-test-batches", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--no-synthetic-fallback", action="store_true", default=False)
    parser.add_argument("--allow-synthetic-fallback", action="store_true", default=False)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_name = f"{args.dataset}_real" if args.dataset == "masld" and args.no_synthetic_fallback else args.dataset
    root = ensure_dir(ROOT / "results" / "dry_run" / result_name)
    print_gpu_info()
    try:
        resolve_device(require_gpu=args.require_gpu and not args.allow_cpu, allow_cpu=args.allow_cpu, gpu_id=args.gpu_id, output_dir=root)
    except Exception as exc:
        write_status(root, "failed", exit_code=2, error=str(exc))
        raise
    results = []
    for model in args.models:
        out = root / model / "seed_0"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_experiment.py"),
            "--dataset",
            args.dataset,
            "--experiment-group",
            "dry_run",
            "--model-name",
            model,
            "--seed",
            "0",
            "--epochs",
            str(args.epochs),
            "--batch-size",
            "8",
            "--output-dir",
            str(out),
            "--dry-run",
            "--max-train-batches",
            str(args.max_train_batches),
            "--max-val-batches",
            str(args.max_val_batches),
            "--max-test-batches",
            str(args.max_test_batches),
        ]
        if args.require_gpu and not args.allow_cpu:
            cmd.append("--require-gpu")
        if args.allow_cpu:
            cmd.append("--allow-cpu")
        if args.gpu_id is not None:
            cmd.extend(["--gpu-id", str(args.gpu_id)])
        if args.no_synthetic_fallback:
            cmd.append("--no-synthetic-fallback")
        if args.allow_synthetic_fallback:
            cmd.append("--allow-synthetic-fallback")
        proc = subprocess.run(cmd, cwd=ROOT)
        results.append({"model": model, "exit_code": proc.returncode, "output_dir": str(out)})
    write_json(root / "dry_run_results.json", {"results": results})
    failed = [r for r in results if r["exit_code"] != 0]
    if failed:
        print("Failed dry-run models:")
        for row in failed:
            print(row)
        return 1
    print("Dry-run completed for all models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
