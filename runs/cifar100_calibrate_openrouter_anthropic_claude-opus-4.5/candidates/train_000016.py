"""
Architecture: Interpolated 3-block CNN (28→56→112 channels with BatchNorm)

Inspiration: train_000011 achieved Pareto dominance over seed with 24→48→96 channels
at 16.95% accuracy and 0.042ms. This candidate interpolates between train_000011 
and larger 3-block variants to find a middle point on the Pareto frontier.

Changes from train_000011:
- Increased channels from 24→48→96 to 28→56→112
- Kept the same 3-block structure with BatchNorm
- Target: ~0.050ms inference with ~20% accuracy (between train_000011 and train_000001)

Expected: Slightly slower than train_000011 but with meaningful accuracy improvement,
aiming to fill the gap between the fast (0.042ms) and accurate (0.065ms) anchors.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InterpolatedCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 28, kernel_size=3, padding=1),
            nn.BatchNorm2d(28),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(28, 56, kernel_size=3, padding=1),
            nn.BatchNorm2d(56),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 1x1
            nn.Conv2d(56, 112, kernel_size=3, padding=1),
            nn.BatchNorm2d(112),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(112, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return InterpolatedCNN()


loss_fn = nn.CrossEntropyLoss()