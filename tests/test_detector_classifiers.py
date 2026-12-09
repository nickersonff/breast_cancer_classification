import pytest
from torch import randn

from pt.models.detector_classifiers import RetinaNetClassifier
from pt.models.model_factory import ModelFactory


@pytest.mark.parametrize("architecture", ["retinanet", "faster-rcnn", "yolo"])
def test_detector_architectures_return_classification_logits(
    architecture: str,
) -> None:
    model = ModelFactory.create_model(architecture, num_classes=2, pretrained=False)
    logits = model(randn(2, 3, 64, 64))

    assert tuple(logits.shape) == (2, 2)


def test_retinanet_classifier_uses_five_pyramid_scales() -> None:
    model = RetinaNetClassifier(num_classes=2, pretrained=False)
    scale_shapes: list[tuple[int, int]] = []
    pyramid_layers = (
        model.smooth_p3,
        model.smooth_p4,
        model.smooth_p5,
        model.extra_p6,
        model.extra_p7,
    )
    hooks = [
        layer.register_forward_hook(
            lambda _module, _inputs, output: scale_shapes.append(
                tuple(output.shape[-2:])
            )
        )
        for layer in pyramid_layers
    ]

    try:
        model(randn(2, 3, 64, 64))
    finally:
        for hook in hooks:
            hook.remove()

    assert sorted(scale_shapes, reverse=True) == [
        (8, 8),
        (4, 4),
        (2, 2),
        (1, 1),
        (1, 1),
    ]
