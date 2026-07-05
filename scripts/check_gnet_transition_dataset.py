#!/usr/bin/env python3
"""
Sanity check script for G-Net Transition Dataset V2.

This script validates the new TransitionNextVisitDatasetV2 implementation
and ensures all requirements from the task redesign are met.

Checks performed:
1. Patient counts per split (train/val/test)
2. Transition sample counts per split
3. Valid transition distribution (min/max/mean/median per patient)
4. Patient leakage checks (no overlap between splits)
5. No padding used as history
6. Adaptation vs evaluation split correctness
7. Sample history_mask validity
8. Random patient examples
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def check_gpu():
    try:
        import torch
        import os
        cuda_available = torch.cuda.is_available()
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "Not set")
        result = {
            "cuda_available": cuda_available,
            "device_count": device_count,
            "device_name": device_name,
            "cuda_visible_devices": visible,
        }
        if not cuda_available:
            result["status"] = "GPU_UNAVAILABLE_IN_THIS_PROCESS"
        else:
            result["status"] = "OK"
        return result
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}


def load_and_check_data():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from src.data.transition_dataset import (
        build_transition_datasets,
        TransitionDatasetSpec,
    )

    config = {
        "history_length": 4,
        "data_path": "data/masld/datasets.h5",
        "dataset_config": {
            "path": "data/masld/datasets.h5",
            "standardize": True,
            "use_static": True,
            "use_time_delta": False,
        },
        "dry_run": False,
    }

    print("Loading datasets...")
    datasets = build_transition_datasets(config, dry_run=False)

    report = {
        "gpu": check_gpu(),
        "dataset_source": datasets.get("source", "unknown"),
        "h5_path": datasets.get("h5_path", "unknown"),
    }

    for split in ["train", "val", "test"]:
        ds = datasets[split]
        report[f"{split}_patients"] = ds.n_patients
        report[f"{split}_transitions"] = len(ds)
        counts = getattr(ds, "valid_transition_counts", [])
        report[f"{split}_valid_transition_stats"] = {
            "min": int(np.min(counts)) if counts else 0,
            "max": int(np.max(counts)) if counts else 0,
            "mean": float(np.mean(counts)) if counts else 0.0,
            "median": float(np.median(counts)) if counts else 0.0,
        }

    print("\n" + "=" * 80)
    print("TRANSITION DATASET SANITY CHECK REPORT")
    print("=" * 80)

    print("\n--- GPU Status ---")
    print(f"CUDA available: {report['gpu']['cuda_available']}")
    print(f"Device count: {report['gpu']['device_count']}")
    print(f"Device name: {report['gpu']['device_name']}")
    print(f"CUDA_VISIBLE_DEVICES: {report['gpu'].get('cuda_visible_devices', 'N/A')}")
    print(f"Status: {report['gpu'].get('status', 'N/A')}")

    print("\n--- Dataset Info ---")
    print(f"Source: {report['dataset_source']}")
    print(f"H5 path: {report['h5_path']}")

    print("\n--- Patient Counts ---")
    print(f"Train patients: {report['train_patients']}")
    print(f"Val patients: {report['val_patients']}")
    print(f"Test patients: {report['test_patients']}")

    print("\n--- Transition Sample Counts ---")
    print(f"Train transitions: {report['train_transitions']}")
    print(f"Val transitions: {report['val_transitions']}")
    print(f"Test transitions: {report['test_transitions']}")

    print("\n--- Valid Transition Distribution Per Split ---")
    for split in ["train", "val", "test"]:
        stats = report[f"{split}_valid_transition_stats"]
        print(
            f"{split}: min={stats['min']} max={stats['max']} mean={stats['mean']:.2f} median={stats['median']:.1f}"
        )

    print("\n--- Patient Leakage Check ---")
    train_patients = set(datasets["train"].patient_keys)
    val_patients = set(datasets["val"].patient_keys)
    test_patients = set(datasets["test"].patient_keys)

    train_val_overlap = train_patients & val_patients
    train_test_overlap = train_patients & test_patients
    val_test_overlap = val_patients & test_patients

    print(f"Train ∩ Val = {len(train_val_overlap)} (should be 0)")
    print(f"Train ∩ Test = {len(train_test_overlap)} (should be 0)")
    print(f"Val ∩ Test = {len(val_test_overlap)} (should be 0)")

    report["patient_leakage"] = {
        "train_val_overlap": len(train_val_overlap),
        "train_test_overlap": len(train_test_overlap),
        "val_test_overlap": len(val_test_overlap),
        "passed": len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0,
    }

    all_transitions_per_patient = defaultdict(list)
    for split in ["train", "val", "test"]:
        ds = datasets[split]
        for sample in ds.samples:
            pat_key = sample["patient_key"]
            target_mask = sample["target_mask"].numpy()
            history_mask = sample["history_mask"].numpy()
            all_transitions_per_patient[pat_key].append({
                "split": split,
                "transition_index": sample["transition_index"],
                "target_transition_index": sample.get("target_transition_index", sample["transition_index"]),
                "time_index": sample["time_index"],
                "num_historical_visits": sample["num_historical_visits"],
                "history_mask_sum": int(history_mask.sum()),
                "target_mask_sum": int(target_mask.sum()),
            })

    per_patient_transition_counts = {k: len(v) for k, v in all_transitions_per_patient.items()}
    counts = list(per_patient_transition_counts.values())

    print("\n--- Valid Transition Distribution Per Patient ---")
    if counts:
        print(f"Min transitions per patient: {np.min(counts)}")
        print(f"Max transitions per patient: {np.max(counts)}")
        print(f"Mean transitions per patient: {np.mean(counts):.2f}")
        print(f"Median transitions per patient: {np.median(counts):.1f}")
        report["transition_distribution"] = {
            "min": int(np.min(counts)),
            "max": int(np.max(counts)),
            "mean": float(np.mean(counts)),
            "median": float(np.median(counts)),
        }
    else:
        print("No patients with transitions found!")
        report["transition_distribution"] = {"error": "No data"}

    print("\n--- Sample Integrity Checks ---")
    padding_issues = []
    mask_issues = []
    target_index_issues = []
    final_eval_issues = []
    for split in ["train", "val", "test"]:
        ds = datasets[split]
        for i, sample in enumerate(ds.samples):
            x_history = sample["x_history"].numpy()
            history_mask = sample["history_mask"].numpy().squeeze(-1)
            x_mask = sample["x_mask"].numpy()
            target_transition_index = int(sample.get("target_transition_index", sample["transition_index"]))
            time_index = int(sample["time_index"])
            valid_ts = list(sample["valid_ts"])
            active_entries = sample.get("active_entries")

            if target_transition_index < 0:
                target_index_issues.append({
                    "split": split,
                    "sample_idx": i,
                    "patient_key": sample["patient_key"],
                    "issue": "negative target_transition_index",
                })

            if not valid_ts or valid_ts[-1] != time_index:
                target_index_issues.append({
                    "split": split,
                    "sample_idx": i,
                    "patient_key": sample["patient_key"],
                    "issue": "target time is not the last valid transition",
                    "time_index": time_index,
                    "valid_ts": valid_ts,
                })

            if active_entries is not None:
                active_np = active_entries.numpy()
                if time_index >= active_np.shape[0] or float(active_np[time_index, 0]) != 1.0:
                    target_index_issues.append({
                        "split": split,
                        "sample_idx": i,
                        "patient_key": sample["patient_key"],
                        "issue": "target index is not marked active",
                        "time_index": time_index,
                    })

            if x_mask.shape != (history_mask.shape[0], x_history.shape[1]):
                mask_issues.append({
                    "split": split,
                    "sample_idx": i,
                    "patient_key": sample["patient_key"],
                    "issue": "x_mask shape mismatch",
                    "x_mask_shape": list(x_mask.shape),
                    "history_mask_shape": list(history_mask.shape),
                    "x_history_shape": list(x_history.shape),
                })
            if not np.array_equal(x_mask, np.repeat(history_mask[:, None], x_history.shape[1], axis=1)):
                mask_issues.append({
                    "split": split,
                    "sample_idx": i,
                    "patient_key": sample["patient_key"],
                    "issue": "x_mask does not broadcast history_mask",
                })

            padding_positions = np.where(history_mask == 0)[0]
            for pos in padding_positions:
                if np.abs(x_history[pos]).sum() > 1e-6:
                    padding_issues.append({
                        "split": split,
                        "sample_idx": i,
                        "patient_key": sample["patient_key"],
                        "position": int(pos),
                        "non_zero_value": float(np.abs(x_history[pos]).sum()),
                    })

            if split == "test" and len(valid_ts) >= 2:
                adaptation_ts = valid_ts[:-1]
                evaluation_t = valid_ts[-1]
                if evaluation_t <= max(adaptation_ts):
                    final_eval_issues.append({
                        "patient_key": sample["patient_key"],
                        "issue": "evaluation transition not after adaptation transitions",
                        "adaptation_ts": adaptation_ts,
                        "evaluation_t": evaluation_t,
                    })

    report["padding_check"] = {"passed": len(padding_issues) == 0, "issues": len(padding_issues)}
    report["history_mask_check"] = {"passed": len(mask_issues) == 0, "issues": len(mask_issues)}
    report["target_index_check"] = {"passed": len(target_index_issues) == 0, "issues": len(target_index_issues)}
    report["test_adaptation_split"] = {"passed": len(final_eval_issues) == 0, "issues": len(final_eval_issues)}

    if padding_issues:
        print(f"FOUND {len(padding_issues)} padding positions with non-zero values!")
        for issue in padding_issues[:5]:
            print(f"  - {issue}")
    else:
        print("PASSED: No padding positions have non-zero values")

    if mask_issues:
        print(f"FOUND {len(mask_issues)} history_mask / x_mask issues!")
        for issue in mask_issues[:5]:
            print(f"  - {issue}")
    else:
        print("PASSED: All history masks are valid")

    if target_index_issues:
        print(f"FOUND {len(target_index_issues)} target index issues!")
        for issue in target_index_issues[:5]:
            print(f"  - {issue}")
    else:
        print("PASSED: All target indices align with valid transitions")

    if final_eval_issues:
        print(f"FOUND {len(final_eval_issues)} test adaptation/eval issues!")
        for issue in final_eval_issues[:5]:
            print(f"  - {issue}")
    else:
        print("PASSED: All test patients have valid adaptation/eval splits")

    test_patient_transition_counts = defaultdict(int)
    for pat_key, transitions in all_transitions_per_patient.items():
        if any(t["split"] == "test" for t in transitions):
            test_patient_transition_counts[pat_key] = len([t for t in transitions if t["split"] == "test"])
    no_adaptation_only = sum(1 for count in test_patient_transition_counts.values() if count < 2)
    report["no_adaptation_only_test_patients"] = int(no_adaptation_only)
    print(f"Patients with <2 valid test transitions: {no_adaptation_only}")

    print("\n--- Random Patient Examples ---")
    import random
    random.seed(42)

    all_patient_keys = list(all_transitions_per_patient.keys())
    sample_patients = random.sample(all_patient_keys, min(5, len(all_patient_keys)))

    patient_examples = {}
    for pat_key in sample_patients:
        transitions = sorted(all_transitions_per_patient[pat_key], key=lambda x: x["time_index"])
        valid_ts = [t["time_index"] for t in transitions]
        split = transitions[0]["split"] if transitions else "unknown"
        adaptation_ts = valid_ts[:-1]
        evaluation_t = valid_ts[-1] if valid_ts else None
        num_hist = transitions[-1]["num_historical_visits"] if transitions else 0
        target_mask_sum = transitions[-1]["target_mask_sum"] if transitions else 0

        example = {
            "patient_key": pat_key,
            "split": split,
            "valid_ts": valid_ts,
            "adaptation_ts": adaptation_ts,
            "evaluation_t": evaluation_t,
            "num_historical_visits": num_hist,
            "target_mask_sum": int(target_mask_sum),
        }
        patient_examples[pat_key] = example

        print(f"\n  Patient: {pat_key}")
        print(f"    Split: {split}")
        print(f"    Valid timesteps: {valid_ts}")
        print(f"    Adaptation timesteps: {adaptation_ts}")
        print(f"    Evaluation timestep: {evaluation_t}")
        print(f"    Final history length: {num_hist}")
        print(f"    Target mask sum: {int(target_mask_sum)}")

    report["patient_examples"] = patient_examples

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    all_passed = (
        report["patient_leakage"]["passed"]
        and report["padding_check"]["passed"]
        and report["history_mask_check"]["passed"]
        and report["test_adaptation_split"]["passed"]
        and report["target_index_check"]["passed"]
    )

    print(f"\nPatient leakage check: {'PASSED' if report['patient_leakage']['passed'] else 'FAILED'}")
    print(f"Padding check: {'PASSED' if report['padding_check']['passed'] else 'FAILED'}")
    print(f"History mask check: {'PASSED' if report['history_mask_check']['passed'] else 'FAILED'}")
    print(f"Test adaptation split: {'PASSED' if report['test_adaptation_split']['passed'] else 'FAILED'}")
    print(f"Target index check: {'PASSED' if report['target_index_check']['passed'] else 'FAILED'}")
    print(f"\nOverall: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")

    report["overall_passed"] = all_passed

    output_path = Path(__file__).parent.parent / "results" / "transition_dataset_sanity_report.json"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nFull report saved to: {output_path}")

    return report


if __name__ == "__main__":
    load_and_check_data()
