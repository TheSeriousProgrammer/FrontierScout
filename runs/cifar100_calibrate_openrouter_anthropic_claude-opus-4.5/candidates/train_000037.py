"""
Architecture: Interpolated 5-block CNN (22→44→88→132→176)

Inspiration: train_000033 (27.04%, 0.038ms) with 20→40→80→120→160 and
train_000030 (30.25%, 0.055ms) with 24→48→96→144→192 define two strong points.
This interpolates exactly between them to find a Pareto point in the gap.

Changes from train_000033:
- Channels increased: 22→44→88→132→176 (midpoint between parents)
- Same 5-block structure with pool at every block
- ~10% channel increase from train_000033
- Target: ~28.5% accuracy at ~0.045ms

Hypothesis: Linear interpolation in channel space should give approximately
linear interpolation in accuracy/speed space, filling the Pareto gap.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Interpolated5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 22, kernel_size=3, padding=1),
            nn.BatchNorm2d(22),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(22, 44, kernel_size=3, padding=1),
            nn.BatchNorm2d(44),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(44, 88, kernel_size=3, padding=1),
            nn.BatchNorm2d(88),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(88, 132, kernel_size=3, padding=1),
            nn.BatchNorm2d(132),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(132, 176, kernel_size=3, padding=1),
            nn.BatchNorm2d(176),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(176, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Interpolated5BlockCNN()


loss_fn = nn.CrossEntropyLoss()