"""
Architecture: Balanced 5-block CNN with uniform scaling (24→48→96→144→192)

Inspiration: train_000024 (24.38%, 0.042ms) used back-heavy scaling (20→40→80→160→256)
which memory says "doesn't help". train_000021 (26.96%, 0.050ms) used 6 blocks.
This tries 5 blocks with uniform 2x scaling throughout.

Changes from train_000024:
- Uniform channel scaling: each block ~doubles (except last)
- Channels: 24→48→96→144→192 (vs 20→40→80→160→256)
- Less aggressive final jump - 144→192 vs 160→256
- Front-loaded capacity with consistent growth

Hypothesis: Uniform scaling might be better than back-heavy for 5-block networks.
The 24→48→96 front end matches train_000021's successful pattern.
Target: >25% accuracy under 0.045ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Balanced5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(96, 144, kernel_size=3, padding=1),
            nn.BatchNorm2d(144),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(144, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Balanced5BlockCNN()


loss_fn = nn.CrossEntropyLoss()