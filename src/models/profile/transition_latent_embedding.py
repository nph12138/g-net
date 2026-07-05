from __future__ import annotations

import torch
from torch import nn


class TransitionLatentEmbedding(nn.Module):
    """Transition-level latent embedding table.

    Each transition (patient, time_step) has a learnable latent vector.
    This allows different time steps to have different latent representations.

    For test patients (unseen during training), we create temporary latent parameters
    for each transition and optimize them with frozen model parameters.
    """

    model_name = "transition_latent"

    def __init__(
        self,
        num_patients: int,
        max_time_steps: int,
        latent_dim: int,
        static_dim: int = 0,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.num_patients = num_patients
        self.max_time_steps = max_time_steps
        self.latent_dim = latent_dim
        self.static_dim = static_dim

        num_transitions = num_patients * max_time_steps
        self.embedding = nn.Embedding(num_transitions, latent_dim)

        if static_dim > 0:
            self.stat_encoder = nn.Sequential(
                nn.Linear(static_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        else:
            self.stat_encoder = None

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def _get_transition_ids(self, patient_ids: torch.Tensor, time_indices: torch.Tensor) -> torch.Tensor:
        """Convert (patient_id, time_index) to flat transition IDs.

        Args:
            patient_ids: (batch_size,)
            time_indices: (batch_size,)

        Returns:
            Flat transition IDs (batch_size,)
        """
        return patient_ids * self.max_time_steps + time_indices

    def get_train_latent(self, patient_ids: torch.Tensor, time_indices: torch.Tensor) -> torch.Tensor:
        """Get latent vectors for training transitions from embedding table.

        Args:
            patient_ids: Tensor of patient IDs (batch_size,)
            time_indices: Tensor of time indices (batch_size,)

        Returns:
            Latent vectors (batch_size, latent_dim)
        """
        transition_ids = self._get_transition_ids(patient_ids, time_indices)
        return self.embedding(transition_ids)

    def get_initialization(self, patient_ids: torch.Tensor, time_indices: torch.Tensor, static: torch.Tensor | None = None) -> torch.Tensor:
        """Get initial latent for a batch of transitions.

        Args:
            patient_ids: Tensor of patient IDs
            time_indices: Tensor of time indices
            static: Static features

        Returns:
            Initial latent vectors (batch_size, latent_dim)
        """
        if static is not None and self.stat_encoder is not None:
            return self.stat_encoder(static)
        return self.get_train_latent(patient_ids, time_indices)

    def create_test_latent(self, batch_size: int, num_steps: int, device: torch.device, init_type: str = "zero") -> nn.Parameter:
        """Create temporary test patient transition-level latent parameters.

        Args:
            batch_size: Number of test patients
            num_steps: Number of time steps per patient
            device: Device to create parameter on
            init_type: Initialization type - "zero", "random", or "train_mean"

        Returns:
            nn.Parameter of shape (batch_size, num_steps, latent_dim)
        """
        if init_type == "zero":
            init = torch.zeros(batch_size, num_steps, self.latent_dim, device=device)
        elif init_type == "random":
            init = torch.randn(batch_size, num_steps, self.latent_dim, device=device) * 0.02
        elif init_type == "train_mean":
            init = self.embedding.weight.mean(dim=0, keepdim=True).expand(batch_size, num_steps, -1)
        else:
            raise ValueError(f"Unknown init_type: {init_type}")

        return nn.Parameter(init)

    def forward(self, patient_ids: torch.Tensor | None = None, time_indices: torch.Tensor | None = None, static: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass to get latent vectors.

        Args:
            patient_ids: Patient IDs for embedding lookup
            time_indices: Time indices for embedding lookup
            static: Static features

        Returns:
            Latent vectors (batch_size, latent_dim) or (batch_size, num_steps, latent_dim)
        """
        if patient_ids is not None and time_indices is not None:
            return self.get_train_latent(patient_ids, time_indices)
        elif static is not None and self.stat_encoder is not None:
            return self.stat_encoder(static)
        else:
            raise ValueError("Either (patient_ids, time_indices) or static must be provided")

    def compute_knn_init(
        self,
        test_static: torch.Tensor,
        train_static: torch.Tensor,
        train_patient_ids: torch.Tensor,
        k: int = 5,
    ) -> torch.Tensor:
        """Compute kNN-initialized latent for test patients at transition level.

        Finds k most similar training patients based on static features,
        and uses the mean of their first learned transition latent embeddings
        as initialization.

        Args:
            test_static: Test patient static features (batch_size, static_dim)
            train_static: Training patient static features (num_train, static_dim)
            train_patient_ids: Training patient IDs (num_train,)
            k: Number of nearest neighbors

        Returns:
            KNN-initialized latent vectors (batch_size, latent_dim)
        """
        test_feat = test_static
        train_feat = train_static

        test_feat_expanded = test_feat.unsqueeze(1).expand(-1, train_static.shape[0], -1)
        train_feat_expanded = train_feat.unsqueeze(0).expand(test_static.shape[0], -1, -1)

        distances = torch.norm(test_feat_expanded - train_feat_expanded, dim=-1)

        _, topk_indices = torch.topk(distances, k=k, largest=False, dim=1)

        batch_size = test_static.shape[0]
        knn_latents = torch.zeros(batch_size, k, self.latent_dim, device=test_static.device)

        for i in range(batch_size):
            similar_patient_ids = train_patient_ids[topk_indices[i]]
            transition_ids = similar_patient_ids * self.max_time_steps
            knn_latents[i] = self.embedding(transition_ids)

        return knn_latents.mean(dim=1)

    def compute_knn_init_sequence(
        self,
        test_static: torch.Tensor,
        train_static: torch.Tensor,
        train_patient_ids: torch.Tensor,
        num_steps: int,
        k: int = 5,
        start_transition_index: int = 1,
    ) -> torch.Tensor:
        """Compute kNN initialization for a sequence of transition latents.

        The returned sequence follows the shifted transition convention:
        step 0 initializes g_t2, step 1 initializes g_t3, and so on when
        ``start_transition_index`` is 1.
        """
        test_feat = test_static
        train_feat = train_static

        test_feat_expanded = test_feat.unsqueeze(1).expand(-1, train_static.shape[0], -1)
        train_feat_expanded = train_feat.unsqueeze(0).expand(test_static.shape[0], -1, -1)
        distances = torch.norm(test_feat_expanded - train_feat_expanded, dim=-1)

        k = min(int(k), int(train_static.shape[0]))
        _, topk_indices = torch.topk(distances, k=k, largest=False, dim=1)

        batch_size = test_static.shape[0]
        out = torch.zeros(batch_size, num_steps, self.latent_dim, device=test_static.device)
        for i in range(batch_size):
            similar_patient_ids = train_patient_ids[topk_indices[i]]
            for step in range(num_steps):
                transition_index = min(start_transition_index + step, self.max_time_steps - 1)
                transition_ids = similar_patient_ids * self.max_time_steps + transition_index
                out[i, step] = self.embedding(transition_ids).mean(dim=0)
        return out
