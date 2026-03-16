"""
Inspired by EfficientNet's MBConv blocks (Tan & Le, 2019) fused with train_000003's separables, adding expansion pointwise, SiLU, and BN for capacity.
Changes: Expand from 64 to 128/256 mid, using dw+pw with upsizing, targeting acc >0.18 at ms <0.06 via inverted flow.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, groups=32, padding=1),  # Depthwise
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 128, kernel_size=1),  # Pointwise expansion
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, groups=128, padding=1),  # Depthwise
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 256, kernel_size=1),  # Pointwise expansion
            nn.BatchNorm2d(256),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()