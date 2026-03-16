"""
Architecture: Fast 3-block CNN (20→40→80 channels)

Inspiration: train_000019 (14.11%, 0.022ms) and train_000017 (22.45%, 0.044ms)
define the fast portion of the Pareto frontier. This interpolates between them.

Changes from train_000019:
- Slightly larger channels: 16→32→64 becomes 20→40→80
- Same 3-block structure
- Target: ~0.030ms with ~17-18% accuracy

Hypothesis: Small channel increase from train_000019 should boost accuracy
meaningfully while staying much faster than train_000017.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Fast3BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 20, kernel_size=3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(20, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 1x1
            nn.Conv2d(40, 80, kernel_size=3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(80, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Fast3BlockCNN()


loss_fn = nn.CrossEntropyLoss()