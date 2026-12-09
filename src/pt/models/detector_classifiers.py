from timm import create_model
from torch import Tensor, cat
from torch.nn import (
    AdaptiveAvgPool2d,
    Conv2d,
    Dropout,
    Flatten,
    Linear,
    Module,
    Sequential,
)
from torch.nn.functional import interpolate, relu
from torchvision.models import ResNet, ResNet50_Weights, resnet50
from torchvision.models.feature_extraction import create_feature_extractor

"""
Models for image classification using the feature extractors of popular object detection architectures.

https://www.sciencedirect.com/science/article/pii/S2589791825000192

"""

class RetinaNetClassifier(Module):
    """Image classifier using a ResNet-50 feature pyramid."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone: ResNet = resnet50(weights=weights)
        self.features = create_feature_extractor(
            backbone,
            return_nodes={
                "layer2": "c3",
                "layer3": "c4",
                "layer4": "c5",
            },
        )
        self.lateral_c3 = Conv2d(512, 256, kernel_size=1)
        self.lateral_c4 = Conv2d(1024, 256, kernel_size=1)
        self.lateral_c5 = Conv2d(2048, 256, kernel_size=1)
        self.smooth_p3 = Conv2d(256, 256, kernel_size=3, padding=1)
        self.smooth_p4 = Conv2d(256, 256, kernel_size=3, padding=1)
        self.smooth_p5 = Conv2d(256, 256, kernel_size=3, padding=1)
        self.extra_p6 = Conv2d(2048, 256, kernel_size=3, stride=2, padding=1)
        self.extra_p7 = Conv2d(256, 256, kernel_size=3, stride=2, padding=1)
        self.pool = AdaptiveAvgPool2d(1)
        self.head = Sequential(
            Flatten(),
            Dropout(0.5),
            Linear(256 * 5, num_classes),
        )

    def forward(self, image: Tensor) -> Tensor:
        features = self.features(image)
        c3, c4, c5 = features["c3"], features["c4"], features["c5"]

        p5 = self.lateral_c5(c5)
        p4 = self.lateral_c4(c4) + interpolate(
            p5, size=c4.shape[-2:], mode="nearest"
        )
        p3 = self.lateral_c3(c3) + interpolate(
            p4, size=c3.shape[-2:], mode="nearest"
        )
        p6 = self.extra_p6(c5)
        p7 = self.extra_p7(relu(p6))

        pooled = cat(
            (
                self.pool(self.smooth_p3(p3)),
                self.pool(self.smooth_p4(p4)),
                self.pool(self.smooth_p5(p5)),
                self.pool(p6),
                self.pool(p7),
            ),
            dim=1,
        )
        return self.head(pooled)


class FasterRCNNClassifier(Module):
    """Image classifier using a pretrained ResNet-50 backbone."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone: ResNet = resnet50(weights=weights)
        self.backbone.fc = Sequential(
            Dropout(0.5),
            Linear(self.backbone.fc.in_features, num_classes),
        )

    def forward(self, image: Tensor) -> Tensor:
        return self.backbone(image)


class YOLOClassifier(Module):
    """Darknet-53 image classifier without YOLOv3 detection heads."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = create_model(
            "darknet53.c2ns_in1k",
            pretrained=pretrained,
            features_only=True,
        )
        channels = self.backbone.feature_info.channels()[-1]
        self.head = Sequential(
            AdaptiveAvgPool2d(1),
            Flatten(),
            Dropout(0.5),
            Linear(channels, num_classes),
        )

    def forward(self, image: Tensor) -> Tensor:
        features = self.backbone(image)
        return self.head(features[-1])
