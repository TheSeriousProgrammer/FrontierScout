"""
Architecture: Extreme speed 2-block CNN (12→32 channels)

Inspiration: train_000019 (14.11%, 0.022ms) showed ultra-minimal networks work.
This pushes even further to find the absolute speed limit while beating seed.

Changes from train_000019:
- Reduced to only 2 conv blocks
- Even smaller channels: 12→32
- Aggressive pooling to minimize computation
- Target: <0.018ms while maintaining >12.5% accuracy (beat seed)

Hypothesis: With BatchNorm, even a tiny 2-block network can learn basic
features sufficient to beat the seed on both metrics.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ExtremeSpeedCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 8x8 (aggressive pooling)
            nn.Conv2d(3, 12, kernel_size=3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(4),  # 4x4 pooling for speed
            # Block 2: 8x8 -> 1x1
            nn.Conv2d(12, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ExtremeSpeedCNN()


loss_fn = nn.CrossEntropyLoss()