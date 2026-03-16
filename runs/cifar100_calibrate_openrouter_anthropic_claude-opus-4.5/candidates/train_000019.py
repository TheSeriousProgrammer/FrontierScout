"""
Architecture: Ultra-minimal speed-focused CNN (16→32→64 with BatchNorm)

Inspiration: train_000011 proved that very small models with BatchNorm can
dominate the seed (16.95% vs 12.23%, 0.042ms vs 0.049ms). This pushes further
to see how small we can go while still beating the seed on both metrics.

Changes from train_000011:
- Reduced channels from 24→48→96 to 16→32→64
- Same 3-block structure with BatchNorm
- Target: <0.035ms inference while maintaining >13% accuracy

Hypothesis: BatchNorm's regularization effect is so strong that even a tiny
network can learn useful features. This explores the extreme fast end of
the Pareto frontier.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UltraMinimalCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 1x1
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return UltraMinimalCNN()


loss_fn = nn.CrossEntropyLoss()