from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pt.learners.local_mammo_learner import MammoLearner
from pt.models.model_factory import ModelFactory
from pt.models.mv_swin_transformer import MVSwinTransformer
from pt.utils.constants import Constants
from pt.utils.dataset_torch import BreastDataset


def _small_model() -> MVSwinTransformer:
    return MVSwinTransformer(
        num_classes=2,
        embed_dim=24,
        depths=(1, 1, 1, 1),
        num_heads=(3, 6, 12, 24),
        window_size=4,
        drop_path_rate=0.0,
    )


def test_mv_swin_accepts_single_and_paired_views() -> None:
    model = MVSwinTransformer(num_classes=2).eval()
    with torch.no_grad():
        single = model(torch.randn(1, 1, 224, 224))
        paired = model(torch.randn(1, 2, 1, 224, 224))
    assert single.shape == (1, 2)
    assert paired.shape == (1, 2)


def test_mv_swin_accepts_single_and_multiview_dataloader_batches() -> None:
    model = _small_model().eval()
    images = torch.randn(4, 3, 68, 72)
    labels = torch.tensor([0, 1, 0, 1])

    single_loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    multiview_loader = DataLoader(
        TensorDataset(images, images.clone(), labels), batch_size=2
    )

    with torch.no_grad():
        for image_batch, _ in single_loader:
            assert model(image_batch).shape == (2, 2)
        for cc_batch, mlo_batch, _ in multiview_loader:
            assert model(cc_batch, mlo_batch).shape == (2, 2)
            assert model(torch.stack((cc_batch, mlo_batch), dim=1)).shape == (2, 2)


def test_mv_swin_training_logits_support_cross_entropy() -> None:
    model = _small_model()
    views = torch.randn(2, 3, 68, 72)
    labels = torch.tensor([0, 1])

    loss = torch.nn.CrossEntropyLoss()(model(views, views), labels)
    loss.backward()

    assert torch.isfinite(loss)


def test_mv_swin_rejects_different_view_shapes() -> None:
    model = _small_model()
    with pytest.raises(ValueError, match="identical"):
        model(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 68, 64))


def test_singleview_dataset_loads_parser_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preprocessed_dir = tmp_path / "preprocessed"
    preprocessed_dir.mkdir()
    np.save(preprocessed_dir / "image.npy", np.zeros((68, 72, 3), dtype=np.float32))
    monkeypatch.setattr(
        Constants,
        "get_config",
        lambda: {"io_dirs": {"preprocess_prefix": "preprocessed"}},
    )
    monkeypatch.setattr(Constants, "get_absolute_project_path", lambda: str(tmp_path))

    image, label = BreastDataset([{"npy": "image.npy"}], [1])[0]

    assert image.shape == (3, 68, 72)
    assert label.item() == 1


def test_multiview_learner_trains_with_dataloader_batch_contract() -> None:
    class TinyMultiViewClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(2, 2)

        def forward(self, cc: torch.Tensor, mlo: torch.Tensor) -> torch.Tensor:
            features = torch.stack(
                (cc.mean(dim=(1, 2, 3)), mlo.mean(dim=(1, 2, 3))), dim=1
            )
            return self.head(features)

    class Writer:
        def add_scalar(self, *args) -> None:
            pass

    images = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(images, images.clone(), labels), batch_size=2)
    learner = MammoLearner(
        train_loader=loader,
        val_loader=loader,
        aggregation_epochs=1,
        architecture="mv_swin_t",
        conf={"hyperparameters": {"num_classes": 2}},
    )
    learner.device = torch.device("cpu")
    learner.num_classes = 2
    learner.writer = Writer()
    learner.build_model = lambda: setattr(learner, "model", TinyMultiViewClassifier())
    learner.save_model = lambda *args: None

    learner.train_multiview()

    assert len(learner.acc_values) == 1


def test_factory_registers_mv_swin_t() -> None:
    assert isinstance(ModelFactory.create_model("mv_swin_t", 2), MVSwinTransformer)
