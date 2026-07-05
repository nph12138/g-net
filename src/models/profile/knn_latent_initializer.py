from __future__ import annotations

import torch
from torch import nn


class KNNLatentInitializer(nn.Module):
    """KNN-based latent initializer for test patients.

    Finds k most similar training patients based on static features,
    and uses their learned latent embeddings as initialization.
    """

    model_name = "knn_init"

    def __init__(
        self,
        latent_embedding: nn.Module,
        static_dim: int,
        k: int = 5,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.latent_embedding = latent_embedding
        self.static_dim = static_dim
        self.k = k

        self.similarity_net = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def find_similar_patients(self, test_static: torch.Tensor, train_static: torch.Tensor, train_patient_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Find k most similar training patients for each test patient.

        Args:
            test_static: Test patient static features (batch_size, static_dim)
            train_static: Training patient static features (num_train, static_dim)
            train_patient_ids: Training patient IDs (num_train,)

        Returns:
            similar_patient_ids: (batch_size, k)
            similar_latents: (batch_size, k, latent_dim)
        """
        test_feat = self.similarity_net(test_static)
        train_feat = self.similarity_net(train_static)

        test_feat_expanded = test_feat.unsqueeze(1).expand(-1, train_static.shape[0], -1)
        train_feat_expanded = train_feat.unsqueeze(0).expand(test_static.shape[0], -1, -1)

        distances = torch.norm(test_feat_expanded - train_feat_expanded, dim=-1)

        _, topk_indices = torch.topk(distances, k=self.k, largest=False, dim=1)

        similar_patient_ids = train_patient_ids[topk_indices]

        batch_size = test_static.shape[0]
        latent_dim = self.latent_embedding.latent_dim
        similar_latents = torch.zeros(batch_size, self.k, latent_dim, device=test_static.device)

        for i in range(batch_size):
            similar_latents[i] = self.latent_embedding.get_train_latent(similar_patient_ids[i])

        return similar_patient_ids, similar_latents

    def compute_init_latent(self, test_static: torch.Tensor, train_static: torch.Tensor, train_patient_ids: torch.Tensor) -> torch.Tensor:
        """Compute initial latent for test patients as mean of similar training patients' latents.

        Args:
            test_static: Test patient static features (batch_size, static_dim)
            train_static: Training patient static features (num_train, static_dim)
            train_patient_ids: Training patient IDs (num_train,)

        Returns:
            Initial latent vectors (batch_size, latent_dim)
        """
        _, similar_latents = self.find_similar_patients(test_static, train_static, train_patient_ids)
        return similar_latents.mean(dim=1)

    def forward(self, test_static: torch.Tensor, train_static: torch.Tensor, train_patient_ids: torch.Tensor) -> torch.Tensor:
        """Compute KNN-initialized latent.

        Args:
            test_static: Test patient static features
            train_static: Training patient static features
            train_patient_ids: Training patient IDs

        Returns:
            KNN-initialized latent vectors
        """
        return self.compute_init_latent(test_static, train_static, train_patient_ids)
