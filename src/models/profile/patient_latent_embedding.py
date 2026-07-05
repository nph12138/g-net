from __future__ import annotations

import torch
from torch import nn


class PatientLatentEmbedding(nn.Module):
    """Patient-level latent embedding table for train patients.

    Each training patient has a learnable latent vector stored in an embedding table.
    During training, these latent vectors are optimized jointly with the model.

    For test patients (unseen during training), we create temporary latent parameters
    and optimize them with frozen model parameters.
    """

    model_name = "patient_latent"

    def __init__(
        self,
        num_patients: int,
        latent_dim: int,
        static_dim: int = 0,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.num_patients = num_patients
        self.latent_dim = latent_dim
        self.static_dim = static_dim

        self.embedding = nn.Embedding(num_patients, latent_dim)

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

    def get_train_latent(self, patient_ids: torch.Tensor) -> torch.Tensor:
        """Get latent vectors for training patients from embedding table.

        Args:
            patient_ids: Tensor of patient IDs (batch_size,)

        Returns:
            Latent vectors (batch_size, latent_dim)
        """
        return self.embedding(patient_ids)

    def get_initialization(self, patient_ids: torch.Tensor, static: torch.Tensor | None = None) -> torch.Tensor:
        """Get initial latent for a batch of patients.

        Args:
            patient_ids: Tensor of patient IDs
            static: Static features for computing train-mean initialization

        Returns:
            Initial latent vectors (batch_size, latent_dim)
        """
        if static is not None and self.stat_encoder is not None:
            return self.stat_encoder(static)
        return self.embedding(patient_ids)

    def create_test_latent(self, batch_size: int, device: torch.device, init_type: str = "zero") -> nn.Parameter:
        """Create a temporary test patient latent parameter.

        Args:
            batch_size: Number of test patients
            device: Device to create parameter on
            init_type: Initialization type - "zero", "random", or "train_mean"

        Returns:
            nn.Parameter of shape (batch_size, latent_dim)
        """
        if init_type == "zero":
            init = torch.zeros(batch_size, self.latent_dim, device=device)
        elif init_type == "random":
            init = torch.randn(batch_size, self.latent_dim, device=device) * 0.02
        elif init_type == "train_mean":
            init = self.embedding.weight.mean(dim=0, keepdim=True).expand(batch_size, -1)
        else:
            raise ValueError(f"Unknown init_type: {init_type}")

        return nn.Parameter(init)

    def forward(self, patient_ids: torch.Tensor | None = None, static: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass to get latent vectors.

        Args:
            patient_ids: Patient IDs for embedding lookup
            static: Static features (used for computing initial latent)

        Returns:
            Latent vectors
        """
        if patient_ids is not None:
            return self.get_train_latent(patient_ids)
        elif static is not None and self.stat_encoder is not None:
            return self.stat_encoder(static)
        else:
            raise ValueError("Either patient_ids or static must be provided")

    def compute_knn_init(
        self,
        test_static: torch.Tensor,
        train_static: torch.Tensor,
        train_patient_ids: torch.Tensor,
        k: int = 5,
    ) -> torch.Tensor:
        """Compute kNN-initialized latent for test patients.

        Finds k most similar training patients based on static features,
        and uses the mean of their learned latent embeddings as initialization.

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
            knn_latents[i] = self.embedding(similar_patient_ids)

        return knn_latents.mean(dim=1)
