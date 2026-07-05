from __future__ import annotations

import logging
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn

from src.data.collate import move_batch_to_device
from src.models.gnet import profile_flags, resolve_latent_init
from src.training.losses import masked_mse
from src.training.targets import select_prediction_target

logger = logging.getLogger(__name__)


def get_latent_mode(model_name: str) -> str:
    """Determine latent mode from model name."""
    _, latent_mode, _, _ = profile_flags(model_name)
    return latent_mode


def model_supports_sequence(model) -> bool:
    """Check if the model backbone supports sequence return mode."""
    if hasattr(model, "backbone"):
        backbone_name = getattr(model.backbone, "model_name", None)
        if backbone_name in ("rnn", "gru", "transformer"):
            return True
    return False


def _as_list(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def _records_from_batch(batch: dict) -> list[dict]:
    batch_size = None
    for key in ("patient_id", "target", "x_history", "x"):
        value = batch.get(key)
        if torch.is_tensor(value):
            batch_size = value.shape[0]
            break
    if batch_size is None:
        raise ValueError("Unable to infer batch size for transition record extraction")

    records: list[dict] = []
    for i in range(batch_size):
        record: dict[str, object] = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                record[key] = value[i]
            elif isinstance(value, list):
                record[key] = value[i]
            else:
                record[key] = value
        records.append(record)
    return records


def _sort_transition_records(records: list[dict]) -> list[dict]:
    return sorted(
        records,
        key=lambda rec: (
            int(_as_list(rec.get("time_index", 0))),
            int(_as_list(rec.get("target_transition_index", rec.get("transition_index", 0)))),
        ),
    )


def _make_single_sample_batch(record: dict, device: torch.device) -> dict:
    batch = {}
    for key, value in record.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0).to(device)
        else:
            batch[key] = [value] if isinstance(value, str) else value
    if "x_history" in batch and "x" not in batch:
        batch["x"] = batch["x_history"]
    if "history_mask" in batch and "x_mask" not in batch and "x_history" in batch:
        batch["x_mask"] = batch["history_mask"].expand(-1, -1, batch["x_history"].shape[-1])
    if "static_features" in batch and "static" not in batch:
        batch["static"] = batch["static_features"]
    return batch


def _freeze_model_params(model) -> list[tuple[torch.nn.Parameter, bool]]:
    states = [(param, param.requires_grad) for param in model.parameters()]
    for param, _ in states:
        param.requires_grad_(False)
    return states


def _restore_model_params(states: list[tuple[torch.nn.Parameter, bool]]) -> None:
    for param, requires_grad in states:
        param.requires_grad_(requires_grad)


def _build_shifted_transition_profile(
    batch: dict,
    g_latent: torch.Tensor,
    g_obs: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Align adapted transition latents with observed history visits.

    ``g_latent[:, 0]`` is learned from the first visible transition
    ``v1 -> v2`` and is attached to the observed visit ``v2``. The first
    history visit has no previous transition latent and receives zeros.
    """
    x = batch.get("x", batch.get("x_history"))
    if x is None:
        raise ValueError("transition profile requires x/x_history in batch")

    batch_size, seq_len = x.shape[:2]
    latent_dim = g_latent.shape[-1]
    latent_seq = torch.zeros(batch_size, seq_len, latent_dim, device=device)

    history_mask = batch.get("history_mask")
    if history_mask is None:
        history_mask = batch.get("x_mask")
        if history_mask is not None and history_mask.dim() == 3:
            history_mask = (history_mask.sum(dim=-1, keepdim=True) > 0).float()
    if history_mask is None:
        real_counts = torch.full((batch_size,), seq_len, device=device, dtype=torch.long)
    else:
        real_counts = history_mask.to(device).squeeze(-1).sum(dim=1).long()

    for row in range(batch_size):
        count = int(real_counts[row].item())
        if count <= 1:
            continue
        start_pos = seq_len - count
        usable = min(count - 1, g_latent.shape[1])
        if usable > 0:
            latent_seq[row, start_pos + 1 : start_pos + 1 + usable] = g_latent[row, :usable]

    if g_obs is not None:
        g_obs_seq = g_obs.to(device).unsqueeze(1).expand(-1, seq_len, -1)
        return torch.cat([g_obs_seq, latent_seq], dim=-1)
    return latent_seq


def run_test_time_adaptation_for_eval(
    model,
    test_batch: dict,
    device: torch.device,
    config: dict,
    is_transition: bool = False,
    knn_reference: dict | None = None,
):
    """Run test-time adaptation for g_latent variants during evaluation.

    For test patients (unseen during training):
    1. Create temporary g_test as nn.Parameter
    2. Freeze all model parameters
    3. Initialize with zero/random/train_mean/kNN
    4. Optimize g_test on test patient's history
    5. Use optimized g_test for prediction
    """
    latent_mode = get_latent_mode(config["model_name"])
    if latent_mode == "none":
        return model(test_batch)["pred"]

    model.eval()

    if "adaptation_samples" in test_batch and "evaluation_sample" in test_batch:
        return _run_patient_level_transition_adaptation(model, test_batch, device, config, knn_reference=knn_reference)

    supports_sequence = model_supports_sequence(model)
    use_sequence_mode = is_transition and supports_sequence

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

    g_obs = None
    if model.use_explicit and model.explicit_profile is not None:
        g_obs = model.explicit_profile(test_batch)
        if g_obs is not None:
            g_obs = g_obs.detach().to(device)

    is_transition_embedding = hasattr(model.latent_embedding, "max_time_steps")
    if use_sequence_mode:
        g_latent = model.latent_embedding.create_test_latent(batch_size, num_steps, device, base_init_type)
    elif is_transition_embedding:
        g_latent_3d = model.latent_embedding.create_test_latent(batch_size, num_steps, device, base_init_type)
        g_latent = nn.Parameter(g_latent_3d[:, -1, :].clone().contiguous())
    else:
        g_latent = model.latent_embedding.create_test_latent(batch_size, device, base_init_type)

    g_latent = g_latent.to(device)

    if init_type == "knn" and hasattr(model.latent_embedding, "embedding"):
        train_static = test_batch.get("train_static")
        train_patient_ids = test_batch.get("train_patient_ids")
        if knn_reference is not None:
            train_static = knn_reference.get("train_static", train_static)
            train_patient_ids = knn_reference.get("train_patient_ids", train_patient_ids)
        if train_static is None or train_patient_ids is None:
            raise RuntimeError("KNN latent initialization requested, but train_static/train_patient_ids were not provided")
        with torch.no_grad():
            if use_sequence_mode and hasattr(model.latent_embedding, "compute_knn_init_sequence"):
                g_latent_init = model.latent_embedding.compute_knn_init_sequence(
                    static.to(device),
                    train_static.to(device),
                    train_patient_ids.to(device),
                    num_steps=num_steps,
                    k=int(config.get("knn_k", 5)),
                    start_transition_index=1,
                )
            else:
                g_latent_init = model.latent_embedding.compute_knn_init(
                    static.to(device),
                    train_static.to(device),
                    train_patient_ids.to(device),
                    k=int(config.get("knn_k", 5)),
                )
                if use_sequence_mode:
                    g_latent_init = g_latent_init.unsqueeze(1).expand(-1, num_steps, -1)
        g_latent = nn.Parameter(g_latent_init)

    g_latent.requires_grad = True

    knn_info = {}
    if init_type == "knn" and hasattr(model.latent_embedding, "embedding"):
        knn_info["init_type"] = "knn"
        knn_info["init_norm"] = float(g_latent.norm().detach().cpu())

    optimizer = torch.optim.Adam([g_latent], lr=adapt_lr)

    for step in range(adaptation_steps):
        optimizer.zero_grad()
        model.train()

        if use_sequence_mode:
            test_batch_adapt = test_batch

            if g_obs is not None:
                g_obs_expanded = g_obs.unsqueeze(1).expand(-1, num_steps, -1)
                full_profile = torch.cat([g_obs_expanded, g_latent], dim=-1)
            else:
                full_profile = g_latent
        else:
            test_batch_adapt = test_batch

            if g_obs is not None:
                full_profile = torch.cat([g_obs, g_latent], dim=-1)
            else:
                full_profile = g_latent

        full_profile = full_profile.to(device)

        out = model(test_batch_adapt, profile=full_profile)
        pred = out["pred"]

        target, mask = select_prediction_target(test_batch)
        if use_sequence_mode:
            target_flat = target
            mask_flat = mask
        else:
            target_flat = target
            mask_flat = mask

        loss = masked_mse(pred, target_flat, mask_flat)

        if adapt_reg > 0:
            loss = loss + adapt_reg * (g_latent ** 2).mean()

        loss.backward()

        assert g_latent.grad is not None, "g_latent must have gradient after backward"

        optimizer.step()

        if step == 0:
            knn_info["initial_loss"] = float(loss.detach().cpu())
        if step == adaptation_steps - 1:
            knn_info["final_loss"] = float(loss.detach().cpu())
            knn_info["final_norm"] = float(g_latent.norm().detach().cpu())

    if knn_info:
        logger.info("[Adaptation] kNN init info: init_norm=%.4f init_loss=%.6f final_loss=%.6f final_norm=%.4f",
                   knn_info.get("init_norm", float("nan")),
                   knn_info.get("initial_loss", float("nan")),
                   knn_info.get("final_loss", float("nan")),
                   knn_info.get("final_norm", float("nan")))

    model.eval()

    with torch.no_grad():
        if use_sequence_mode:
            if g_obs is not None:
                g_obs_expanded = g_obs.unsqueeze(1).expand(-1, num_steps, -1)
                full_profile = torch.cat([g_obs_expanded, g_latent], dim=-1)
            else:
                full_profile = g_latent
        else:
            full_profile = g_latent
            if g_obs is not None:
                full_profile = torch.cat([g_obs, full_profile], dim=-1)

        full_profile = full_profile.to(device)
        out = model(test_batch, profile=full_profile)
        return out["pred"]


def _run_patient_level_transition_adaptation(
    model,
    patient_group: dict,
    device: torch.device,
    config: dict,
    knn_reference: dict | None = None,
):
    latent_mode = get_latent_mode(config["model_name"])
    if latent_mode == "none":
        eval_batch = _make_single_sample_batch(patient_group["evaluation_sample"], device)
        return model(eval_batch)["pred"]

    model.eval()
    param_states = _freeze_model_params(model)
    adaptation_steps = int(config.get("adaptation_steps", 50))
    adapt_lr = float(config.get("adaptation_lr", 1e-3))
    adapt_reg = float(config.get("adaptation_reg", 0.0))
    init_type = resolve_latent_init(config, use_knn_init=getattr(model, "use_knn_init", False))
    base_init_type = "zero" if init_type == "knn" else init_type

    try:
        eval_sample = patient_group["evaluation_sample"]
        eval_batch = _make_single_sample_batch(eval_sample, device)
        g_obs = None
        if getattr(model, "use_explicit", False) and getattr(model, "explicit_profile", None) is not None:
            g_obs = model.explicit_profile(eval_batch)
            if g_obs is not None:
                g_obs = g_obs.detach().to(device)

        if latent_mode == "transition":
            g_latent = model.latent_embedding.create_test_latent(1, len(patient_group["adaptation_samples"]) + 1, device, base_init_type)
            g_latent = g_latent.to(device)
        else:
            g_latent = model.latent_embedding.create_test_latent(1, device, base_init_type).to(device)

        if init_type == "knn" and hasattr(model.latent_embedding, "embedding"):
            if knn_reference is None or knn_reference.get("train_static") is None or knn_reference.get("train_patient_ids") is None:
                raise RuntimeError("KNN latent initialization requested, but train_static/train_patient_ids were not provided")
            train_static = knn_reference["train_static"].to(device)
            train_patient_ids = knn_reference["train_patient_ids"].to(device)
            static = eval_batch.get("static")
            if static is None:
                raise RuntimeError("KNN latent initialization requested, but evaluation sample has no static features")
            with torch.no_grad():
                if latent_mode == "transition" and hasattr(model.latent_embedding, "compute_knn_init_sequence"):
                    g_latent_init = model.latent_embedding.compute_knn_init_sequence(
                        static.to(device),
                        train_static,
                        train_patient_ids,
                        num_steps=g_latent.shape[1],
                        k=int(config.get("knn_k", 5)),
                        start_transition_index=1,
                    )
                else:
                    g_latent_init = model.latent_embedding.compute_knn_init(
                        static.to(device),
                        train_static,
                        train_patient_ids,
                        k=int(config.get("knn_k", 5)),
                    )
            g_latent = nn.Parameter(g_latent_init.to(device))

        g_latent.requires_grad = True
        optimizer = torch.optim.Adam([g_latent], lr=adapt_lr)

        adaptation_records = patient_group["adaptation_samples"]
        if not adaptation_records:
            with torch.no_grad():
                if latent_mode == "transition":
                    profile = _build_shifted_transition_profile(eval_batch, g_latent, g_obs, device)
                else:
                    profile = g_latent
                if g_obs is not None and latent_mode != "transition":
                    profile = torch.cat([g_obs, profile], dim=-1)
                out = model(eval_batch, profile=profile)
                return out["pred"]

        for step in range(adaptation_steps):
            optimizer.zero_grad()
            losses = []
            for adapt_idx, record in enumerate(adaptation_records):
                adapt_batch = _make_single_sample_batch(record, device)
                if latent_mode == "transition":
                    profile = g_latent[:, adapt_idx, :]
                else:
                    profile = g_latent
                if g_obs is not None:
                    profile = torch.cat([g_obs, profile], dim=-1)
                out = model(adapt_batch, profile=profile)
                target = adapt_batch["target"]
                mask = adapt_batch["target_mask"]
                losses.append(masked_mse(out["pred"], target, mask))
            loss = torch.stack(losses).mean()
            if adapt_reg > 0:
                loss = loss + adapt_reg * (g_latent ** 2).mean()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            if latent_mode == "transition":
                profile = _build_shifted_transition_profile(eval_batch, g_latent, g_obs, device)
            else:
                profile = g_latent
            if g_obs is not None and latent_mode != "transition":
                profile = torch.cat([g_obs, profile], dim=-1)
            out = model(eval_batch, profile=profile)
            return out["pred"]
    finally:
        _restore_model_params(param_states)


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    device: torch.device,
    *,
    max_batches: int | None = None,
    latent_mode: str = "none",
    config: dict | None = None,
    is_transition: bool = False,
    transition_eval_mode: str = "final",
    knn_reference: dict | None = None,
):
    model.eval()
    preds, targets, masks = [], [], []
    if is_transition and transition_eval_mode == "final":
        records_by_patient: dict[str, list[dict]] = defaultdict(list)
        batch_seen = 0
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch_seen += 1
            batch = move_batch_to_device(batch, device)
            for record in _records_from_batch(batch):
                patient_key = record.get("patient_key")
                records_by_patient[str(patient_key)].append(record)

        for patient_key, records in records_by_patient.items():
            ordered = _sort_transition_records(records)
            if not ordered:
                continue
            final_record = ordered[-1]
            adaptation_records = ordered[:-1]
            patient_group = {
                "patient_key": patient_key,
                "adaptation_samples": adaptation_records,
                "evaluation_sample": final_record,
            }
            if latent_mode != "none" and config is not None:
                with torch.enable_grad():
                    pred = run_test_time_adaptation_for_eval(
                        model,
                        patient_group,
                        device,
                        config,
                        is_transition=is_transition,
                        knn_reference=knn_reference,
                    )
            else:
                eval_batch = _make_single_sample_batch(final_record, device)
                out = model(eval_batch)
                pred = out["pred"]

            y = final_record["target"]
            y_mask = final_record["target_mask"]
            preds.append(np.asarray(pred.detach().cpu().numpy()).squeeze())
            targets.append(np.asarray(y.detach().cpu().numpy()).squeeze())
            masks.append(np.asarray(y_mask.detach().cpu().numpy()).squeeze())
        if not preds:
            return np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0))
        return np.stack(preds, axis=0), np.stack(targets, axis=0), np.stack(masks, axis=0)

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch = move_batch_to_device(batch, device)

        if latent_mode != "none" and config is not None:
            with torch.enable_grad():
                pred = run_test_time_adaptation_for_eval(
                    model,
                    batch,
                    device,
                    config,
                    is_transition,
                    knn_reference=knn_reference,
                )
        else:
            out = model(batch)
            pred = out["pred"]

        y, y_mask = select_prediction_target(batch)
        preds.append(pred.detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())
        masks.append(y_mask.detach().cpu().numpy())
    return np.concatenate(preds, axis=0), np.concatenate(targets, axis=0), np.concatenate(masks, axis=0)
