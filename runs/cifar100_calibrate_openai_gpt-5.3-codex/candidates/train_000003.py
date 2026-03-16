"""
Tiny MobileNetV2-style classifier.

Inspiration:
- Inverted residual + linear bottleneck from MobileNetV2.
- CIFAR adaptation with a compact channel schedule.

Changes vs parent:
- More expressive blocks per FLOP via expansion + depthwise convolutions.
- Early downsampling and compact head for efficient CPU inference.
- Label smoothing for improved calibration/generalization.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InvertedResidual(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, expand: int) -> None:
        super().__init__()
        hidden = c_in * expand
        self.use_res = stride == 1 and c_in == c_out

        layers = []
        if expand != 1:
            layers += [
                nn.Conv2d(c_in, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]

        layers += [
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class MobileNetV2Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
        )

        self.features = nn.Sequential(
            InvertedResidual(24, 24, stride=1, expand=1),
            InvertedResidual(24, 32, stride=2, expand=4),
            InvertedResidual(32, 32, stride=1, expand=4),
            InvertedResidual(32, 64, stride=2, expand=4),
            InvertedResidual(64, 64, stride=1, expand=4),
            InvertedResidual(64, 96, stride=2, expand=4),
            InvertedResidual(96, 96, stride=1, expand=4),
            nn.Conv2d(96, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return MobileNetV2Tiny()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)