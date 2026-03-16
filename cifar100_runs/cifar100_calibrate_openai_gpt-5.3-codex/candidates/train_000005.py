"""
RepVGG-style plain Conv-BN-ReLU network (no residual branches at inference path).

Inspiration:
- VGG/RepVGG philosophy: straightforward stacked 3x3 convolutions are CPU-friendly.
- CIFAR small-image pyramids with progressive downsampling.

Changes vs parent:
- Stronger stage-wise feature extractor with normalization.
- Uses strided conv downsampling rather than pooling-only transitions.
- Slightly wider mid/late stages for improved class separability.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_bn_relu(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class PlainRepStyleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32, 1),
            conv_bn_relu(32, 32, 1),

            conv_bn_relu(32, 64, 2),
            conv_bn_relu(64, 64, 1),

            conv_bn_relu(64, 128, 2),
            conv_bn_relu(128, 128, 1),

            conv_bn_relu(128, 160, 2),
            conv_bn_relu(160, 160, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return PlainRepStyleCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)