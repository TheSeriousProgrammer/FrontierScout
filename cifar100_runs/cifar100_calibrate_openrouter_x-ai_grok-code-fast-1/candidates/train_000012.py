"""
Current architecture: Hybrids train_000004's BN with train_000003's depthwise separables for efficiency recovery.
Inspirations: BN (Ioffe & Szegedy, 2015) for training boost, depthwise/pointwise conves (Howard et al., 2017) for param ops reduction, aiming CIFAR scaling.
Changes: BN after each conv (incl. depthwise/pointwise), aiming acc>0.15 (vs parent's 0.0878) at ms<0.06 (vs 0.0459), reversing separables' capacity loss.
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
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, groups=32, padding=1),  # Depthwise
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, groups=64, padding=1),  # Depthwise
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 160, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(160),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()