from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.collate import move_batch_to_device
from src.data.masld_dataset import make_masld_loaders
from src.data.mimic_dataset import make_mimic_loaders
from src.models.gnet import build_model, profile_flags, resolve_latent_init
from src.training.evaluator import collect_predictions
from src.training.losses import masked_mse
from src.training.metrics import compute_metrics, compute_macro_rmse_all, compute_macro_mae_all, extract_all_feature_metrics, write_metric_tables
from src.training.targets import select_prediction_target
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.config import save_yaml
from src.utils.gpu import resolve_device
from src.utils.io import ensure_dir, utc_now, write_json, write_status
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def build_loaders(dataset: str, config: dict[str, Any], *, dry_run: bool):
    if dataset == "masld_transition" or (dataset == "masld" and config.get("use_transition_dataset", True) and not config.get("legacy_dataset", False)):
        from src.data.transition_dataset import make_transition_loaders
        return make_transition_loaders(config, dry_run=dry_run)
    if dataset == "masld":
        if config.get("legacy_dataset", False):
            print("DEPRECATED WARNING: using legacy MASLD dataset path. Padding-tail / last-target logic is deprecated.")
        return make_masld_loaders(config, dry_run=dry_run)
    if dataset == "mimic":
        return make_mimic_loaders(config, dry_run=dry_run)
    raise ValueError(f"Unknown dataset: {dataset}")


def record_batch_shapes(path: Path, batch: dict[str, Any]) -> None:
    shapes = {}
    for key, value in batch.items():
        shapes[key] = list(value.shape) if torch.is_tensor(value) else str(type(value))
    write_json(path, shapes)


def get_latent_mode(model_name: str) -> str:
    """Determine latent mode from model name."""
    _, latent_mode, _, _ = profile_flags(model_name)
    return latent_mode


def build_knn_reference(datasets: dict[str, Any]) -> dict[str, torch.Tensor] | None:
    """Build static-feature reference tensors for kNN latent initialization."""
    train_dataset = datasets.get("train")
    if train_dataset is None or not hasattr(train_dataset, "static") or train_dataset.static is None:
        return None

    train_static = torch.as_tensor(train_dataset.static[: train_dataset.n_patients], dtype=torch.float32)
    train_patient_ids = torch.arange(train_dataset.n_patients, dtype=torch.long)
    return {
        "train_static": train_static,
        "train_patient_ids": train_patient_ids,
    }


def load_compatible_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load checkpoint weights whose tensor shapes match the current model.

    Cross-domain transfer uses the same architecture but different numbers of
    training patients. Patient latent embedding tables therefore cannot be
    loaded strictly; shared backbone/head/profile weights still can.
    """
    payload = torch.load(checkpoint_path, map_location=device)
    source_state = payload.get("model_state", payload)
    target_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and tuple(value.shape) == tuple(target_state[key].shape)
    }
    target_state.update(compatible)
    model.load_state_dict(target_state)
    extra = payload.get("extra", {})
    extra = dict(extra)
    extra["compatible_keys_loaded"] = len(compatible)
    extra["source_keys_total"] = len(source_state)
    extra["skipped_keys"] = sorted(set(source_state) - set(compatible))
    return extra


def run_test_time_adaptation(
    model,
    test_batch: dict,
    device: torch.device,
    config: dict,
    is_transition: bool = False,
):
    """Run test-time adaptation for g_latent variants.

    For test patients (unseen during training):
    1. Create temporary g_test as nn.Parameter
    2. Freeze all model parameters
    3. Initialize with zero/random/train_mean/kNN
    4. Optimize g_test on test patient's history
    5. Use optimized g_test for prediction

    Args:
        model: Trained model with latent embedding
        test_batch: Test batch containing x, static, patient_id
        device: Device to run on
        config: Configuration dict
        is_transition: Whether using transition-level latent

    Returns:
        Predictions after adaptation
    """
    latent_mode = get_latent_mode(config["model_name"])
    if latent_mode == "none":
        return model(test_batch)["pred"]

    model.eval()

    adaptation_steps = int(config.get("adaptation_steps", 50))
    adapt_lr = float(config.get("adaptation_lr", 1e-3))
    adapt_reg = float(config.get("adaptation_reg", 0.0))
    init_type = resolve_latent_init(config, use_knn_init=getattr(model, "use_knn_init", False))
    base_init_type = "zero" if init_type == "knn" else init_type

    patient_ids = test_batch.get("patient_id")
    static = test_batch.get("static")
    x = test_batch.get("x")

    batch_size = x.shape[0]
    num_steps = x.shape[1] if x.dim() > 2 else 1

    if is_transition:
        g_latent = model.latent_embedding.create_test_latent(batch_size, num_steps, device, base_init_type)
    else:
        g_latent = model.latent_embedding.create_test_latent(batch_size, device, base_init_type)

    g_latent = g_latent.to(device)

    if init_type == "knn" and hasattr(model.latent_embedding, "embedding"):
        train_static = test_batch.get("train_static")
        train_patient_ids = test_batch.get("train_patient_ids")
        if train_static is not None and train_patient_ids is not None:
            with torch.no_grad():
                g_latent_init = model.latent_embedding.compute_knn_init(
                    static.to(device),
                    train_static.to(device),
                    train_patient_ids.to(device),
                )
            if is_transition:
                g_latent_init = g_latent_init.unsqueeze(1).expand(-1, num_steps, -1)
            g_latent = nn.Parameter(g_latent_init)

    g_latent.requires_grad = True

    params_to_optimize = [g_latent]
    optimizer = torch.optim.Adam(params_to_optimize, lr=adapt_lr)

    for step in range(adaptation_steps):
        optimizer.zero_grad()

        if is_transition:
            g_latent_expanded = g_latent.unsqueeze(1).expand(-1, num_steps, -1)
            g_latent_expanded = g_latent_expanded.reshape(batch_size * num_steps, -1)
            x_flat = x.reshape(batch_size * num_steps, -1)

            test_batch_adapt = {
                "x": x_flat,
                "static": static,
                "patient_id": patient_ids,
            }

            temp_profile = g_latent_expanded
            temp_profile = temp_profile.reshape(batch_size, num_steps, -1)
        else:
            test_batch_adapt = test_batch.copy()
            temp_profile = g_latent

        temp_profile = temp_profile.to(device)

        out = model(test_batch_adapt, profile=temp_profile)
        pred = out["pred"]

        if is_transition:
            target, mask = select_prediction_target(test_batch)
            target_flat = target.reshape(batch_size * num_steps, -1)
            mask_flat = mask.reshape(batch_size * num_steps, -1) if mask is not None else None
        else:
            target, mask = select_prediction_target(test_batch)
            target_flat = target
            mask_flat = mask

        loss = masked_mse(pred, target_flat, mask_flat)

        if adapt_reg > 0:
            loss = loss + adapt_reg * (g_latent ** 2).mean()

        loss.backward()
        optimizer.step()

    model.train()

    with torch.no_grad():
        temp_profile = g_latent.unsqueeze(1).expand(-1, num_steps, -1) if is_transition else g_latent
        temp_profile = temp_profile.to(device)
        out = model(test_batch, profile=temp_profile)
        return out["pred"]


class DummyOptimizer:
    """Dummy optimizer that does nothing for non-latent variants."""

    def zero_grad(self):
        pass

    def step(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def train_one_run(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    started_at = utc_now()
    write_status(output_dir, "running", started_at=started_at, exit_code=None, error=None)
    logger = setup_logger("gnet_train", output_dir / "train.log")
    try:
        set_seed(int(config.get("seed", 0)))
        device, env = resolve_device(
            require_gpu=bool(config.get("require_gpu", True)),
            allow_cpu=bool(config.get("allow_cpu", False)),
            gpu_id=config.get("gpu_id"),
            output_dir=output_dir,
        )
        write_json(output_dir / "environment.json", env)
        save_yaml(output_dir / "config.yaml", config)
        datasets, loaders = build_loaders(config["dataset"], config, dry_run=bool(config.get("dry_run", False)))
        spec = datasets["spec"]
        knn_reference = build_knn_reference(datasets)
        first_batch = next(iter(loaders["train"]))
        record_batch_shapes(output_dir / "batch_shapes.json", first_batch)
        model = build_model(config["model_name"], spec, config=config).to(device)
        init_checkpoint = config.get("init_checkpoint")
        init_checkpoint_meta = None
        if init_checkpoint:
            init_checkpoint_meta = load_compatible_checkpoint(model, init_checkpoint, device)

        latent_mode = get_latent_mode(config["model_name"])
        is_transition = latent_mode == "transition"
        effective_latent_init = resolve_latent_init(config, use_knn_init=getattr(model, "use_knn_init", False))

        train_params = list(model.parameters())
        if hasattr(model, "backbone"):
            if hasattr(model.backbone, "parameters"):
                train_params = list(model.backbone.parameters())
            if hasattr(model, "explicit_profile") and model.explicit_profile is not None:
                train_params.extend(list(model.explicit_profile.parameters()))
            if hasattr(model, "latent_embedding") and model.latent_embedding is not None:
                train_params.extend(list(model.latent_embedding.parameters()))
            if hasattr(model, "head"):
                train_params.extend(list(model.head.parameters()))

        optimizer = torch.optim.AdamW(train_params, lr=float(config.get("lr", 1e-3)), weight_decay=float(config.get("weight_decay", 1e-4)))
        epochs = int(config.get("epochs", 5))
        max_train_batches = config.get("max_train_batches")
        max_val_batches = config.get("max_val_batches")

        use_adaptation = latent_mode != "none"
        monitor_metric_name = "val_macro_rmse_all_after_adaptation" if use_adaptation else "val_macro_rmse_all"
        best_monitor = float("inf")
        best_checkpoint_meta = None

        for epoch in range(epochs):
            model.train()
            losses = []
            for batch_idx, batch in enumerate(loaders["train"]):
                if max_train_batches is not None and batch_idx >= int(max_train_batches):
                    break
                batch = move_batch_to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)

                patient_ids = batch.get("patient_id") if latent_mode != "none" else None

                if latent_mode != "none":
                    out = model(batch, patient_ids=patient_ids)
                else:
                    out = model(batch)
                target, mask = select_prediction_target(batch)
                loss = masked_mse(out["pred"], target, mask)

                if hasattr(model, "profile_l2"):
                    loss = loss + float(config.get("profile_l2", 0.0)) * model.profile_l2().to(device)
                if not torch.isfinite(loss):
                    raise RuntimeError("NaN or Inf loss detected")
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))

            pred_v, target_v, mask_v = collect_predictions(
                model,
                loaders["val"],
                device,
                max_batches=max_val_batches,
                latent_mode=latent_mode,
                config=config,
                is_transition=is_transition,
                transition_eval_mode=str(config.get("transition_eval_mode", "final")),
                knn_reference=knn_reference,
            )
            val_metrics = compute_metrics(pred_v, target_v, mask_v, feature_names=spec.feature_names, system_map=spec.system_map)
            val_macro_rmse_all = compute_macro_rmse_all(val_metrics)
            val_macro_mae_all = compute_macro_mae_all(val_metrics)
            all_feature_val = extract_all_feature_metrics(pred_v, target_v, mask_v, spec.feature_names)
            val_macro_r2_all = all_feature_val.get("macro_r2_all")

            val_loss = val_metrics["overall"]["rmse"]
            monitor_value = val_macro_rmse_all

            logger.info("epoch=%s train_loss=%.6f val_macro_rmse_all=%.6f val_macro_mae_all=%.6f val_macro_r2_all=%s monitor=%s",
                       epoch, float(np.mean(losses)), val_macro_rmse_all, val_macro_mae_all,
                       f"{val_macro_r2_all:.6f}" if val_macro_r2_all is not None else "N/A",
                       monitor_metric_name)

            if monitor_value < best_monitor:
                best_monitor = monitor_value
                best_checkpoint_meta = {
                    "epoch": epoch,
                    "train_loss": float(np.mean(losses)),
                    "val_macro_rmse_all": val_macro_rmse_all,
                    "val_macro_mae_all": val_macro_mae_all,
                    "val_macro_r2_all": val_macro_r2_all,
                    "monitor_metric_name": monitor_metric_name,
                    "monitor_metric_value": monitor_value,
                    "latent_mode": latent_mode,
                    "latent_init": effective_latent_init,
                    "adaptation_steps": config.get("adaptation_steps", 50),
                    "adaptation_lr": config.get("adaptation_lr", 1e-3),
                    "adaptation_reg": config.get("adaptation_reg", 0.0),
                    "model_name": config["model_name"],
                    "evaluated_with_adaptation": use_adaptation,
                    "output_dim": spec.output_dim,
                    "feature_names": spec.feature_names,
                    "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
                    "init_checkpoint_meta": init_checkpoint_meta,
                }
                save_checkpoint(output_dir / "checkpoint_best.pt", model, best_checkpoint_meta)
                write_json(output_dir / "checkpoint_best_meta.json", best_checkpoint_meta)
                logger.info("[Checkpoint] epoch=%s monitor=%s value=%.6f saved checkpoint_best.pt", epoch, monitor_metric_name, monitor_value)

        load_checkpoint(output_dir / "checkpoint_best.pt", model, device)
        model.eval()

        pred, target, mask = collect_predictions(
            model,
            loaders["test"],
            device,
            max_batches=config.get("max_test_batches"),
            latent_mode=latent_mode,
            config=config,
            is_transition=is_transition,
            transition_eval_mode=str(config.get("transition_eval_mode", "final")),
            knn_reference=knn_reference,
        )
        metrics = compute_metrics(pred, target, mask, feature_names=spec.feature_names, system_map=spec.system_map)
        all_feature_metrics = extract_all_feature_metrics(pred, target, mask, spec.feature_names)

        full_metrics = {
            **metrics,
            "macro_rmse_all": all_feature_metrics["macro_rmse_all"],
            "macro_mae_all": all_feature_metrics["macro_mae_all"],
            "macro_r2_all": all_feature_metrics["macro_r2_all"],
            "micro_rmse_all": all_feature_metrics["micro_rmse_all"],
            "micro_mae_all": all_feature_metrics["micro_mae_all"],
            "per_feature_rmse": all_feature_metrics["per_feature_rmse"],
            "per_feature_mae": all_feature_metrics["per_feature_mae"],
            "per_feature_r2": all_feature_metrics["per_feature_r2"],
        }
        write_json(output_dir / "metrics.json", full_metrics)
        write_metric_tables(output_dir, metrics)
        np.savez_compressed(output_dir / "predictions.npz", pred=pred, target=target, mask=mask)

        summary_data = {
            "status": "completed",
            "monitor_metric_name": monitor_metric_name,
            "best_val_monitor": best_monitor,
            "best_checkpoint_meta": best_checkpoint_meta,
            "test_macro_rmse_all": all_feature_metrics["macro_rmse_all"],
            "test_macro_mae_all": all_feature_metrics["macro_mae_all"],
            "test_macro_r2_all": all_feature_metrics["macro_r2_all"],
            "test_micro_rmse_all": all_feature_metrics["micro_rmse_all"],
            "test_micro_mae_all": all_feature_metrics["micro_mae_all"],
            "latent_mode": latent_mode,
            "latent_init": effective_latent_init,
            "adaptation_steps": config.get("adaptation_steps", 50),
            "adaptation_lr": config.get("adaptation_lr", 1e-3),
            "adaptation_reg": config.get("adaptation_reg", 0.0),
            "evaluated_checkpoint": "checkpoint_best.pt",
            "checkpoint_epoch": best_checkpoint_meta["epoch"] if best_checkpoint_meta else None,
        }
        write_json(output_dir / "summary.json", summary_data)
        write_status(output_dir, "completed", started_at=started_at, finished_at=utc_now(), exit_code=0, completed_markers={"config": True, "checkpoint": True, "metrics": True, "predictions": True})
        return metrics
    except Exception as exc:
        logger.error("run failed: %s", exc)
        (output_dir / "failure_trace.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_status(output_dir, "failed", started_at=started_at, finished_at=utc_now(), exit_code=1, error=str(exc))
        raise
