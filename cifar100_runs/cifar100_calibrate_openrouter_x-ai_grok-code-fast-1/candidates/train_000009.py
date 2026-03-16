"""
Current architecture: Enhances train_000004 with attention blocks.
Inspirations: SE-Net squeeze-and-excitation (Hu et al., 2018), EfficientNet efficiency.
Changes: Added SE modules post-BN convs, hoping for focused features to push accuracy >0.02.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.global_avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        s = self.global_avg(x).view(b, c)
        s = self.fc(s).view(b, c, 1, 1)
        return x * s


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            SEBlock(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            SEBlock(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            SEBlock(160),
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