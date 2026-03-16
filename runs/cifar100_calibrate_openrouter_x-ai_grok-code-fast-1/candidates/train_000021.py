"""
Inspired by EfficientNet/MobileNet ideas (Howard et al., 2017; Tan & Le, 2019) for separable convs, adding BatchNorm for stabilization and SiLU (Swish) for smoother activations.
Base changes from parent train_000003: Insert BN after conv blocks and replace ReLU with SiLU, boosting capacity for acc >0.15 with minimal ms increase.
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
            nn.Conv2d(32, 64, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, groups=64, padding=1),  # Depthwise for 160 equiv
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 160, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(160),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()