from __future__ import annotations

import torch
from torch import nn

from src.models.backbones.gru import GRUPredictor
from src.models.backbones.locf import LOCFPredictor
from src.models.backbones.mlp import MLPPredictor
from src.models.backbones.rnn import RNNPredictor
from src.models.backbones.transformer import TransformerPredictor
from src.models.profile.explicit_profile import ExplicitProfileEncoder
from src.models.profile.patient_latent_embedding import PatientLatentEmbedding
from src.models.profile.transition_latent_embedding import TransitionLatentEmbedding


class GNetPredictor(nn.Module):
    """G-Net predictor with optional g_obs and g_latent profiles.

    Architecture:
        x_history → Backbone → h
        static → g_obs_encoder → g_obs
        patient/transition_id → latent_embedding → g_latent (train) / g_latent_param (test)
        [h, g_obs, g_latent] → Prediction Head → y_hat

    For transition-level GNet, g_latent is shifted onto the observed history:
        g_t2 learned from v1→v2 is attached to observed visit v2 when predicting
        later visits. A final prediction from v1..v4 therefore uses
        [0, g_t2, g_t3, g_t4] across the history sequence, not an unobserved
        g_t5.

    Variant definitions:
        - Base: no g_obs, no g_latent
        - gobs: g_obs only, no g_latent
        - gnet: g_obs + patient-level g_latent
        - gnet_knn: g_obs + patient-level g_latent + kNN initialization
        - gnet_trans: g_obs + transition-level g_latent
        - gnet_trans_knn: g_obs + transition-level g_latent + kNN initialization
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        static_dim: int,
        input_dim: int,
        explicit_dim: int = 16,
        latent_dim: int = 16,
        latent_mode: str = "none",
        use_explicit: bool = False,
        use_knn_init: bool = False,
        num_patients: int = 0,
        max_time_steps: int = 10,
        profile_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.static_dim = static_dim
        self.explicit_dim = explicit_dim
        self.latent_dim = latent_dim
        self.latent_mode = latent_mode
        self.use_explicit = use_explicit
        self.use_knn_init = use_knn_init

        self.explicit_profile = ExplicitProfileEncoder(static_dim, explicit_dim) if use_explicit else None

        profile_dim = 0
        if use_explicit:
            profile_dim += explicit_dim

        if latent_mode == "patient":
            self.latent_embedding = PatientLatentEmbedding(
                num_patients=num_patients,
                latent_dim=latent_dim,
                static_dim=static_dim if not use_explicit else 0,
            )
            profile_dim += latent_dim
        elif latent_mode == "transition":
            self.latent_embedding = TransitionLatentEmbedding(
                num_patients=num_patients,
                max_time_steps=max_time_steps,
                latent_dim=latent_dim,
                static_dim=static_dim if not use_explicit else 0,
            )
            profile_dim += latent_dim
        else:
            self.latent_embedding = None

        self.profile_dropout = nn.Dropout(profile_dropout)
        self.profile_dim = profile_dim

        self.head = nn.Linear(backbone.hidden_dim + profile_dim, backbone.output_dim)

    def _history_latent_indices(self, batch: dict, device: torch.device) -> torch.Tensor:
        """Return transition latent indices aligned with the history sequence.

        Transition latents are shifted: a latent learned from ``v1 -> v2`` is
        attached to the observed visit ``v2`` when predicting later visits. The
        first observed visit therefore has no previous transition latent and
        receives index ``-1``.
        """
        x = batch.get("x", batch.get("x_history"))
        if x is None:
            raise ValueError("transition latent sequence requires x/x_history in batch")

        batch_size, seq_len = x.shape[:2]
        history_mask = batch.get("history_mask")
        if history_mask is None:
            history_mask = batch.get("x_mask")
            if history_mask is not None and history_mask.dim() == 3:
                history_mask = (history_mask.sum(dim=-1, keepdim=True) > 0).float()
        if history_mask is None:
            history_mask = torch.ones(batch_size, seq_len, 1, device=device)
        history_mask = history_mask.to(device)
        real_counts = history_mask.squeeze(-1).sum(dim=1).long()

        target_indices = batch.get("target_transition_index", batch.get("transition_index"))
        if target_indices is None:
            target_indices = real_counts
        elif not torch.is_tensor(target_indices):
            target_indices = torch.as_tensor(target_indices, device=device, dtype=torch.long)
        else:
            target_indices = target_indices.to(device=device, dtype=torch.long)
        if target_indices.dim() == 0:
            target_indices = target_indices.view(1).expand(batch_size)

        latent_indices = torch.full((batch_size, seq_len), -1, device=device, dtype=torch.long)
        for row in range(batch_size):
            count = int(real_counts[row].item())
            if count <= 0:
                continue
            start_pos = seq_len - count
            if count == 1:
                latent_indices[row, start_pos] = int(target_indices[row].item())
                continue
            first_transition_idx = int(target_indices[row].item()) - count + 1
            for offset in range(1, count):
                latent_idx = first_transition_idx + offset - 1
                if latent_idx >= 0:
                    latent_indices[row, start_pos + offset] = latent_idx
        return latent_indices

    def _build_transition_profile_sequence(
        self,
        batch: dict,
        patient_ids: torch.Tensor,
        g_obs: torch.Tensor | None,
    ) -> torch.Tensor:
        x = batch.get("x", batch.get("x_history"))
        if x is None:
            raise ValueError("transition profile sequence requires x/x_history in batch")

        device = patient_ids.device
        batch_size, seq_len = x.shape[:2]
        latent_indices = self._history_latent_indices(batch, device)
        valid = latent_indices >= 0

        g_latent_seq = torch.zeros(batch_size, seq_len, self.latent_dim, device=device)
        if valid.any():
            row_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, seq_len)[valid]
            flat_patient_ids = patient_ids.to(device).unsqueeze(1).expand(-1, seq_len)[valid]
            flat_latent_indices = latent_indices[valid]
            g_latent_seq[row_idx, torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)[valid]] = (
                self.latent_embedding.get_train_latent(flat_patient_ids, flat_latent_indices)
            )

        parts = []
        if g_obs is not None:
            parts.append(g_obs.unsqueeze(1).expand(-1, seq_len, -1))
        parts.append(g_latent_seq)
        return self.profile_dropout(torch.cat(parts, dim=-1))

    def build_profile(self, batch: dict, patient_ids: torch.Tensor | None = None) -> torch.Tensor | None:
        """Build profile tensor from g_obs and g_latent.

        Args:
            batch: Data batch containing x, static, etc.
            patient_ids: Patient IDs for embedding lookup (training only)

        Returns:
            Profile tensor (batch_size, profile_dim) or None if no profile
        """
        parts = []

        g_obs = None
        if self.explicit_profile is not None:
            g_obs = self.explicit_profile(batch)
            if g_obs is not None:
                parts.append(g_obs)

        if self.latent_embedding is not None:
            if patient_ids is not None:
                if self.latent_mode == "transition":
                    return self._build_transition_profile_sequence(batch, patient_ids, g_obs)
                else:
                    g_latent = self.latent_embedding.get_train_latent(patient_ids)
            else:
                static = batch.get("static")
                g_latent = self.latent_embedding.get_initialization(None, static=static)
            parts.append(g_latent)

        if not parts:
            return None

        return self.profile_dropout(torch.cat(parts, dim=-1))

    def _supports_return_sequence(self) -> bool:
        return hasattr(self.backbone, "model_name") and self.backbone.model_name in ("rnn", "gru", "transformer")

    @staticmethod
    def _pool_sequence_profile(batch: dict, profile: torch.Tensor) -> torch.Tensor:
        """Pool a sequence profile for non-sequential backbones such as MLP."""
        if profile.dim() != 3:
            return profile
        history_mask = batch.get("history_mask")
        if history_mask is None:
            history_mask = batch.get("x_mask")
            if history_mask is not None and history_mask.dim() == 3:
                history_mask = (history_mask.sum(dim=-1, keepdim=True) > 0).float()
        if history_mask is None:
            return profile.mean(dim=1)
        history_mask = history_mask.to(profile.device).float()
        denom = history_mask.sum(dim=1).clamp_min(1.0)
        return (profile * history_mask).sum(dim=1) / denom

    def forward(
        self,
        batch: dict,
        profile: torch.Tensor | None = None,
        patient_ids: torch.Tensor | None = None,
        return_details: bool = False,
        return_sequence: bool = False,
    ):
        """Forward pass.

        Args:
            batch: Data batch
            profile: Pre-computed profile tensor (if None, builds from batch)
            patient_ids: Patient IDs for latent embedding lookup
            return_details: Whether to return additional details
            return_sequence: Whether to return full sequence (for transition-level)

        Returns:
            Dictionary with 'pred' and optionally 'details'
        """
        if profile is None:
            profile = self.build_profile(batch, patient_ids)

        if self.latent_mode == "transition" and self._supports_return_sequence():
            out = self.backbone(batch, profile=None, use_head=False, return_sequence=True, return_details=return_details)
            h_seq = out["pred"]

            if profile is not None:
                if profile.dim() == 3:
                    h_seq = torch.cat([h_seq, profile], dim=-1)
                else:
                    profile_expanded = profile.unsqueeze(1).expand(-1, h_seq.shape[1], -1)
                    h_seq = torch.cat([h_seq, profile_expanded], dim=-1)

            history_mask = batch.get("history_mask")
            if history_mask is None:
                history_mask = batch.get("x_mask")
                if history_mask is not None and history_mask.dim() == 3:
                    history_mask = (history_mask.sum(dim=-1, keepdim=True) > 0).float()
            if history_mask is None:
                pooled_h = h_seq[:, -1, :]
            else:
                history_mask = history_mask.to(h_seq.device).float()
                denom = history_mask.sum(dim=1).clamp_min(1.0)
                pooled_h = (h_seq * history_mask).sum(dim=1) / denom
            pred = self.head(pooled_h)

            return {"pred": pred, "details": out.get("details", {})}

        elif self.latent_mode in ("patient", "transition"):
            out = self.backbone(batch, profile=None, use_head=False, return_details=return_details)
            h = out["pred"]

            if profile is not None:
                profile = self._pool_sequence_profile(batch, profile)
                h = torch.cat([h, profile], dim=-1)

            pred = self.head(h)
            return {"pred": pred, "details": out.get("details", {})}

        else:
            out = self.backbone(batch, profile=profile, use_head=True, return_details=return_details)
            return out

    def get_latent_embedding_table(self):
        """Get the latent embedding table for kNN initialization.

        Returns:
            nn.Embedding if available, None otherwise
        """
        if self.latent_embedding is not None:
            return self.latent_embedding.embedding
        return None

    def get_stat_encoder(self):
        """Get the static encoder for computing train-mean initialization.

        Returns:
            nn.Module if available, None otherwise
        """
        if self.latent_embedding is not None:
            return self.latent_embedding.stat_encoder
        return None


def profile_flags(model_name: str) -> tuple[str, str, bool, bool]:
    """Parse model name to determine profile configuration.

    Returns:
        base_name: mlp, rnn, gru, transformer, locf
        latent_mode: none, patient, transition
        use_explicit: whether to use g_obs
        use_knn_init: whether to use kNN initialization
    """
    use_knn_init = "_knn" in model_name
    use_trans = "_trans" in model_name

    if "_gnet" in model_name:
        base_name = model_name.replace("_gnet", "").replace("_knn", "").replace("_trans", "")
        use_explicit = True
        if use_trans:
            latent_mode = "transition"
        else:
            latent_mode = "patient"
    elif "_gobs" in model_name:
        base_name = model_name.replace("_gobs", "")
        use_explicit = True
        latent_mode = "none"
    else:
        base_name = model_name
        use_explicit = False
        latent_mode = "none"

    return base_name, latent_mode, use_explicit, use_knn_init


def resolve_latent_init(config: dict, *, use_knn_init: bool = False) -> str:
    """Resolve the effective latent initialization strategy.

    Model-name suffixes such as ``_knn`` override the config because they are
    part of the model variant semantics. The returned value is normalized to the
    internal strategy names used by the adaptation code.
    """

    if use_knn_init:
        return "knn"

    latent_init = str(config.get("latent_init", "zero")).strip().lower()
    if latent_init in ("random_normal", "random"):
        return "random"
    if latent_init in ("train_mean", "zero", "knn"):
        return latent_init
    return latent_init


def build_model(model_name: str, spec, *, config: dict):
    """Build model based on model name and configuration.

    Args:
        model_name: Model name (e.g., 'mlp', 'gru_gobs', 'rnn_gnet_knn')
        spec: Dataset spec
        config: Configuration dict

    Returns:
        Built model
    """
    base_name, latent_mode, use_explicit, use_knn_init = profile_flags(model_name)

    explicit_dim = int(config.get("explicit_dim", 16))
    latent_dim = int(config.get("latent_dim", 16))
    hidden_dim = int(config.get("hidden_dim", 128))
    use_time_delta = bool(config.get("model_use_time_delta", False))

    backbone_profile_dim = explicit_dim if use_explicit and latent_mode == "none" else 0

    if base_name == "locf":
        model = LOCFPredictor(spec.input_dim, spec.output_dim)
    elif base_name == "mlp":
        model = MLPPredictor(
            spec.input_dim,
            spec.output_dim,
            spec.history_length,
            hidden_dim=hidden_dim,
            profile_dim=backbone_profile_dim,
            use_time_delta=use_time_delta,
        )
    elif base_name == "rnn":
        model = RNNPredictor(
            spec.input_dim,
            spec.output_dim,
            hidden_dim=hidden_dim,
            profile_dim=backbone_profile_dim,
            use_time_delta=use_time_delta,
        )
    elif base_name == "gru":
        model = GRUPredictor(
            spec.input_dim,
            spec.output_dim,
            hidden_dim=hidden_dim,
            profile_dim=backbone_profile_dim,
            use_time_delta=use_time_delta,
        )
    elif base_name == "transformer":
        model = TransformerPredictor(
            spec.input_dim,
            spec.output_dim,
            spec.history_length,
            hidden_dim=hidden_dim,
            n_heads=int(config.get("n_heads", 4)),
            num_layers=int(config.get("num_layers", 2)),
            profile_dim=backbone_profile_dim,
            use_time_delta=use_time_delta,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    if use_explicit or latent_mode != "none":
        model = GNetPredictor(
            model,
            static_dim=spec.static_dim,
            input_dim=spec.input_dim,
            explicit_dim=explicit_dim,
            latent_dim=latent_dim,
            latent_mode=latent_mode,
            use_explicit=use_explicit,
            use_knn_init=use_knn_init,
            num_patients=spec.num_train_patients if latent_mode != "none" else 0,
            max_time_steps=getattr(spec, "max_transition_index", 0) or getattr(spec, "history_length", 1),
            profile_dropout=float(config.get("profile_dropout", 0.0)),
        )

    setattr(model, "use_knn_init", use_knn_init)

    return model
