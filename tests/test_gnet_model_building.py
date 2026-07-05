from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.backbones.gru import GRUPredictor
from src.models.gnet import GNetPredictor, build_model, resolve_latent_init


def make_spec():
    return SimpleNamespace(
        input_dim=4,
        output_dim=2,
        static_dim=3,
        history_length=5,
        num_train_patients=11,
        feature_names=["f1", "f2"],
        system_map={},
    )


def test_gru_gobs_passes_explicit_profile_dim_to_backbone():
    model = build_model("gru_gobs", make_spec(), config={"explicit_dim": 7})

    assert isinstance(model, GNetPredictor)
    assert isinstance(model.backbone, GRUPredictor)
    assert model.backbone.profile_dim == 7
    assert model.backbone.head.in_features == model.backbone.hidden_dim + 7


def test_gru_gnet_knn_marks_knn_init_and_keeps_backbone_profile_dim_zero():
    model = build_model("gru_gnet_knn", make_spec(), config={"latent_init": "zero"})

    assert isinstance(model, GNetPredictor)
    assert model.use_knn_init is True
    assert model.backbone.profile_dim == 0
    assert resolve_latent_init({"latent_init": "zero"}, use_knn_init=model.use_knn_init) == "knn"


def test_random_normal_latent_init_is_normalized():
    assert resolve_latent_init({"latent_init": "random_normal"}) == "random"
