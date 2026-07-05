#!/usr/bin/env python
"""Re-evaluate existing best checkpoints with corrected all-feature protocol.

This script:
1. Loads existing checkpoint_best.pt files
2. Re-runs validation and test evaluation with adaptation for gnet variants
3. Saves results to a separate reevaluation subdirectory (NEVER overwrites original)
4. Outputs to {result_dir}/reevaluation/ directory

Output directory structure:
  {result_dir}/reevaluation/
    metrics.json
    summary.json
    predictions.npz
    feature_metrics.csv
    system_metrics.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.evaluator import collect_predictions
from src.training.metrics import compute_metrics, compute_macro_rmse_all, compute_macro_mae_all, extract_all_feature_metrics, write_metric_tables
from src.utils.checkpoint import load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def find_all_checkpoints(results_root: Path) -> list[dict]:
    """Find all checkpoint_best.pt files under results_root."""
    checkpoints = []
    for ckpt_path in results_root.rglob("checkpoint_best.pt"):
        result_dir = ckpt_path.parent
        if result_dir.name == "reevaluation":
            continue
        checkpoints.append({
            "checkpoint_path": ckpt_path,
            "result_dir": result_dir,
        })
    return checkpoints


def reevaluate_one(
    ckpt_info: dict,
    config: dict,
    device: torch.device,
) -> dict | None:
    """Re-evaluate a single checkpoint."""
    from src.data.loader import build_loaders
    from src.models.registry import get_model_class

    result_dir = ckpt_info["result_dir"]
    ckpt_path = ckpt_info["checkpoint_path"]

    logger.info(f"Loading checkpoint: {ckpt_path}")
    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
    except Exception as exc:
        logger.warning(f"Failed to load checkpoint: {exc}")
        return None

    extra = checkpoint.get("extra", {})
    model_name = extra.get("model_name", config.get("model_name", "rnn_gnet"))

    logger.info(f"Building model: {model_name}")
    datasets, loaders = build_loaders(config["dataset"], config, dry_run=False)
    spec = datasets["spec"]

    from src.models.registry import build_model
    model = build_model(model_name, spec, config=config).to(device)

    latent_mode = "none"
    if hasattr(model, "latent_embedding") and model.latent_embedding is not None:
        latent_mode = "patient"
    is_transition = latent_mode == "transition"

    load_checkpoint(ckpt_path, model, device)
    model.eval()

    latent_mode_from_ckpt = extra.get("latent_mode", "none")
    use_adaptation = latent_mode_from_ckpt != "none"
    monitor_metric_name = f"val_macro_rmse_all_after_adaptation" if use_adaptation else "val_macro_rmse_all"

    logger.info(f"Running validation evaluation (adaptation={use_adaptation})...")
    pred_v, target_v, mask_v = collect_predictions(
        model,
        loaders["val"],
        device,
        max_batches=config.get("max_val_batches"),
        latent_mode=latent_mode_from_ckpt,
        config=config,
        is_transition=is_transition,
    )
    val_metrics = compute_metrics(pred_v, target_v, mask_v, feature_names=spec.feature_names, system_map=spec.system_map)
    val_macro_rmse_all = compute_macro_rmse_all(val_metrics)
    val_macro_mae_all = compute_macro_mae_all(val_metrics)
    all_feature_val = extract_all_feature_metrics(pred_v, target_v, mask_v, spec.feature_names)
    val_macro_r2_all = all_feature_val.get("macro_r2_all")

    logger.info(f"Running test evaluation (adaptation={use_adaptation})...")
    pred_t, target_t, mask_t = collect_predictions(
        model,
        loaders["test"],
        device,
        max_batches=config.get("max_test_batches"),
        latent_mode=latent_mode_from_ckpt,
        config=config,
        is_transition=is_transition,
    )
    test_metrics = compute_metrics(pred_t, target_t, mask_t, feature_names=spec.feature_names, system_map=spec.system_map)
    all_feature_test = extract_all_feature_metrics(pred_t, target_t, mask_t, spec.feature_names)

    return {
        "val_metrics": val_metrics,
        "val_macro_rmse_all": val_macro_rmse_all,
        "val_macro_mae_all": val_macro_mae_all,
        "val_macro_r2_all": val_macro_r2_all,
        "test_metrics": test_metrics,
        "all_feature_test": all_feature_test,
        "checkpoint_extra": extra,
        "latent_mode": latent_mode_from_ckpt,
        "monitor_metric_name": monitor_metric_name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-evaluate existing best checkpoints.")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--dataset", choices=["masld", "mimic"], default="masld")
    parser.add_argument("--model-name", type=str, default=None, help="Filter by model name (substring match)")
    parser.add_argument("--experiment-group", type=str, default=None, help="Filter by experiment group")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="List checkpoints without re-evaluating")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    config = {
        "dataset": args.dataset,
        "history_length": 4 if args.dataset == "masld" else 8,
        "horizon": 1,
        "batch_size": 16,
        "max_val_batches": None,
        "max_test_batches": None,
    }

    checkpoints = find_all_checkpoints(args.results_root)

    if args.model_name:
        checkpoints = [c for c in checkpoints if args.model_name in str(c["result_dir"])]
    if args.experiment_group:
        checkpoints = [c for c in checkpoints if args.experiment_group in str(c["result_dir"])]

    logger.info(f"Found {len(checkpoints)} checkpoints to re-evaluate")

    if args.dry_run:
        for ckpt in checkpoints:
            logger.info(f"  [dry-run] {ckpt['result_dir']}")
        return 0

    results = []
    for i, ckpt_info in enumerate(checkpoints):
        logger.info(f"[{i+1}/{len(checkpoints)}] Processing {ckpt_info['result_dir']}")

        result_dir = ckpt_info["result_dir"]
        reeval_dir = result_dir / "reevaluation"

        if reeval_dir.exists():
            logger.info(f"  Reevaluation already exists at {reeval_dir}, skipping (to re-run, delete the directory)")
            results.append({
                "result_dir": str(result_dir),
                "reeval_dir": str(reeval_dir),
                "status": "skipped_existing",
            })
            continue

        result = reevaluate_one(ckpt_info, config, device)
        if result is None:
            logger.warning(f"  Re-evaluation failed, skipping")
            results.append({
                "result_dir": str(result_dir),
                "status": "failed",
            })
            continue

        reeval_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(reeval_dir / "predictions.npz",
                           pred=result["all_feature_test"].get("pred"),
                           target=result["test_metrics"].get("pred"),
                           mask=result["all_feature_test"].get("mask"))

        full_metrics = {
            **result["test_metrics"],
            "macro_rmse_all": result["all_feature_test"]["macro_rmse_all"],
            "macro_mae_all": result["all_feature_test"]["macro_mae_all"],
            "macro_r2_all": result["all_feature_test"]["macro_r2_all"],
            "micro_rmse_all": result["all_feature_test"]["micro_rmse_all"],
            "micro_mae_all": result["all_feature_test"]["micro_mae_all"],
            "per_feature_rmse": result["all_feature_test"]["per_feature_rmse"],
            "per_feature_mae": result["all_feature_test"]["per_feature_mae"],
            "per_feature_r2": result["all_feature_test"]["per_feature_r2"],
        }
        with open(reeval_dir / "metrics.json", "w") as f:
            json.dump(full_metrics, f, indent=2)

        write_metric_tables(reeval_dir, result["test_metrics"])

        summary = {
            "status": "completed",
            "reevaluated": True,
            "reevaluation_protocol": "all_feature_macro_metric",
            "monitor_metric_name": result["monitor_metric_name"],
            "val_macro_rmse_all": result["val_macro_rmse_all"],
            "val_macro_mae_all": result["val_macro_mae_all"],
            "val_macro_r2_all": result["val_macro_r2_all"],
            "test_macro_rmse_all": result["all_feature_test"]["macro_rmse_all"],
            "test_macro_mae_all": result["all_feature_test"]["macro_mae_all"],
            "test_macro_r2_all": result["all_feature_test"]["macro_r2_all"],
            "latent_mode": result["latent_mode"],
            "checkpoint_extra": result["checkpoint_extra"],
            "source_result_dir": str(result_dir),
        }
        with open(reeval_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"  val_macro_rmse_all={result['val_macro_rmse_all']:.6f} test_macro_rmse_all={result['all_feature_test']['macro_rmse_all']:.6f}")
        results.append({
            "result_dir": str(result_dir),
            "reeval_dir": str(reeval_dir),
            "status": "completed",
            "val_macro_rmse_all": result["val_macro_rmse_all"],
            "test_macro_rmse_all": result["all_feature_test"]["macro_rmse_all"],
        })

    logger.info(f"\nRe-evaluation complete: {len(results)} checkpoints processed")

    completed = [r for r in results if r.get("status") == "completed"]
    if completed:
        import csv
        csv_path = ROOT / "results" / f"reevaluation_{args.dataset}_{Path(__file__).stem}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["result_dir", "reeval_dir", "status", "val_macro_rmse_all", "test_macro_rmse_all"])
            writer.writeheader()
            writer.writerows(results)
        logger.info(f"Saved re-evaluation results to {csv_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
