"""
Seed-inspired plain CNN with lightweight extra mixing (no BatchNorm).

Inspiration:
- Parent seed's CPU-friendly Conv-ReLU-Pool structure.
- VGG-like local feature enrichment via an extra conv per stage.

Changes vs parents:
- Keeps normalization-free path for fast CPU execution.
- Adds one cheap 1x1 mixing conv in deeper stages to improve representation.
- Uses AvgPool downsampling and a slightly wider late stage for better CIFAR-100 separation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SeedPlusLiteCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 36, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(36, 36, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),

            nn.Conv2d(36, 72, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(72, 72, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),

            nn.Conv2d(72, 144, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(144, 144, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(144, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return SeedPlusLiteCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.03)