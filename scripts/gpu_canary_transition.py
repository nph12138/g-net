#!/usr/bin/env python3
"""
GPU Canary Test for G-Net Models with Transition Dataset V2.

This script performs minimal forward/backward/adaptation tests for all model types.
It requires a visible GPU for the real canary run; if no GPU is available in this
process it reports ``GPU_UNAVAILABLE_IN_THIS_PROCESS`` and skips training.

Tests:
1. base (MLP/RNN/GRU/Transformer)
2. gobs (MLP/RNN/GRU/Transformer with explicit profile)
3. gnet_patient (MLP/RNN/GRU/Transformer with patient-level latent)
4. gnet_transition (MLP/RNN/GRU/Transformer with transition-level latent)

Each model runs 1 epoch, 2 batches max.
"""

from __future__ import annotations

import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader


def check_gpu_status():
    print("=" * 80)
    print("GPU STATUS CHECK")
    print("=" * 80)

    status = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "device_name": "N/A",
        "cuda_visible_devices": "Not set",
        "status": "GPU_UNAVAILABLE_IN_THIS_PROCESS",
    }

    if torch.cuda.is_available():
        try:
            status["device_name"] = torch.cuda.get_device_name(0)
            status["status"] = "OK"
        except Exception as e:
            status["error"] = str(e)

    status["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "Not set")

    print(f"CUDA available: {status['cuda_available']}")
    print(f"Device count: {status['device_count']}")
    print(f"Device name: {status['device_name']}")
    print(f"CUDA_VISIBLE_DEVICES: {status['cuda_visible_devices']}")
    print(f"Status: {status['status']}")

    return status


def get_device(require_gpu=True):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if require_gpu:
        raise RuntimeError("GPU unavailable in this process")
    raise RuntimeError("GPU unavailable in this process")


def canary_forward_backward():
    print("\n" + "=" * 80)
    print("CANARY TEST: Forward/Backward for all models")
    print("=" * 80)

    from src.data.transition_dataset import build_transition_datasets
    from src.models.gnet import build_model, profile_flags
    from src.data.collate import longitudinal_collate

    config = {
        "history_length": 4,
        "data_path": "data/masld/datasets.h5",
        "dataset_config": {
            "path": "data/masld/datasets.h5",
            "standardize": True,
            "use_static": True,
            "use_time_delta": False,
        },
        "use_transition_dataset": True,
        "dry_run": True,
        "legacy_dataset": False,
    }

    try:
        print("\nLoading transition dataset...")
        datasets = build_transition_datasets(config, dry_run=True)
        spec = datasets["spec"]
        print(f"Dataset loaded: train={len(datasets['train'])} samples, train_patients={spec.num_train_patients}")
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        return {"status": "ERROR", "error": f"Dataset loading failed: {e}"}

    device = get_device(require_gpu=True)

    model_names = [
        "mlp",
        "mlp_gobs",
        "rnn_gnet",
        "rnn_gnet_knn",
        "rnn_gnet_trans",
        "rnn_gnet_trans_knn",
    ]

    results = {}
    for model_name in model_names:
        print(f"\n--- Testing {model_name} ---")
        try:
            model = build_model(model_name, spec, config=config)
            model = model.to(device)
            model.train()
            _, latent_mode, _, _ = profile_flags(model_name)
            print(f"  use_knn_init={getattr(model, 'use_knn_init', False)} latent_mode={latent_mode}")

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            train_ds = datasets["train"]
            if len(train_ds) > 2:
                indices = [0, 1]
            else:
                indices = [0]

            for idx in indices:
                sample = train_ds[idx]
                batch = longitudinal_collate([sample])
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

                from src.training.targets import select_prediction_target
                target, mask = select_prediction_target(batch)

                from src.training.losses import masked_mse

                if latent_mode != "none":
                    out = model(batch, patient_ids=batch.get("patient_id"))
                else:
                    out = model(batch)
                pred = out["pred"]

                loss = masked_mse(pred, target, mask)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                print(f"  Batch {idx}: loss={float(loss.detach()):.6f} - OK")

            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            results[model_name] = {"status": "PASSED"}

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            print(f"  Trace: {traceback.format_exc()[:500]}")
            results[model_name] = {"status": "FAILED", "error": str(e)}

    return results


def canary_adaptation_test():
    print("\n" + "=" * 80)
    print("CANARY TEST: Adaptation for gnet models")
    print("=" * 80)

    from src.data.transition_dataset import build_transition_datasets
    from src.models.gnet import build_model
    from src.data.collate import longitudinal_collate
    from src.training.evaluator import collect_predictions

    config = {
        "model_name": "rnn_gnet",
        "history_length": 4,
        "data_path": "data/masld/datasets.h5",
        "dataset_config": {
            "path": "data/masld/datasets.h5",
            "standardize": True,
            "use_static": True,
            "use_time_delta": False,
        },
        "use_transition_dataset": True,
        "dry_run": True,
        "adaptation_steps": 2,
        "adaptation_lr": 1e-3,
        "legacy_dataset": False,
    }

    try:
        datasets = build_transition_datasets(config, dry_run=True)
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        return {"status": "ERROR", "error": f"Dataset loading failed: {e}"}

    device = get_device(require_gpu=True)

    model_names = [
        "rnn_gnet",
        "rnn_gnet_knn",
        "rnn_gnet_trans",
        "rnn_gnet_trans_knn",
    ]

    results = {}
    for model_name in model_names:
        print(f"\n--- Testing adaptation for {model_name} ---")
        try:
            spec = datasets["spec"]
            model_config = dict(config)
            model_config["model_name"] = model_name
            model = build_model(model_name, spec, config=model_config)
            model = model.to(device)
            model.eval()

            test_ds = datasets["test"]
            test_loader = DataLoader(test_ds, batch_size=min(4, max(1, len(test_ds))), shuffle=False, collate_fn=longitudinal_collate)

            pred, target, mask = collect_predictions(
                model,
                test_loader,
                device,
                latent_mode="patient" if model_name.endswith("_gnet") and not model_name.endswith("_trans") else "transition",
                config=model_config,
                is_transition=True,
                transition_eval_mode="final",
            )

            print(f"  Adaptation/eval: pred.shape={pred.shape}, target.shape={target.shape}, mask.shape={mask.shape} - OK")

            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            results[model_name] = {"status": "PASSED"}

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            print(f"  Trace: {traceback.format_exc()[:500]}")
            results[model_name] = {"status": "FAILED", "error": str(e)}

    return results


def main():
    print("G-Net GPU Canary Test")
    print("=" * 80)

    gpu_status = check_gpu_status()

    if gpu_status["status"] == "GPU_UNAVAILABLE_IN_THIS_PROCESS":
        print("\n" + "=" * 80)
        print("CRITICAL: GPU is not available in this process.")
        print("According to the requirements:")
        print("- GPU must be available for real training")
        print("- Static code checks can proceed without GPU")
        print("- Real canary training/evaluation is stopped here")
        print("=" * 80)
        output_dir = ROOT / "results"
        output_dir.mkdir(exist_ok=True)
        report = {
            "gpu_status": gpu_status,
            "forward_backward_results": {},
            "adaptation_results": {},
            "overall_passed": False,
            "gpu_available_for_training": False,
            "skipped_reason": "GPU_UNAVAILABLE_IN_THIS_PROCESS",
        }
        report_path = output_dir / "gpu_canary_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nFull report saved to: {report_path}")
        return 1

    forward_backward_results = canary_forward_backward()
    adaptation_results = canary_adaptation_test()

    print("\n" + "=" * 80)
    print("CANARY TEST SUMMARY")
    print("=" * 80)

    all_passed = True

    print("\nForward/Backward Tests:")
    for model_name, result in forward_backward_results.items():
        status = result.get("status", "UNKNOWN")
        print(f"  {model_name}: {status}")
        if status != "PASSED":
            all_passed = False

    print("\nAdaptation Tests:")
    for model_name, result in adaptation_results.items():
        status = result.get("status", "UNKNOWN")
        print(f"  {model_name}: {status}")
        if status != "PASSED":
            all_passed = False

    print(f"\nOverall: {'ALL CANARY TESTS PASSED' if all_passed else 'SOME TESTS FAILED OR NOT RUN'}")
    print(f"GPU Status: {gpu_status['status']}")

    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    report = {
        "gpu_status": gpu_status,
        "forward_backward_results": forward_backward_results,
        "adaptation_results": adaptation_results,
        "overall_passed": all_passed,
        "gpu_available_for_training": gpu_status["status"] == "OK",
    }

    report_path = output_dir / "gpu_canary_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nFull report saved to: {report_path}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
