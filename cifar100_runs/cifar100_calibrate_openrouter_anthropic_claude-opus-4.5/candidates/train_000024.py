"""
Architecture: 5-block CNN with back-heavy channel scaling (20→40→80→160→256)

Inspiration: train_000006 (26.49%, 0.070ms) uses 32→64→128→192→256.
The memory mentions train_000020 achieved 25.95% at 0.048ms with reduced channels.
This tries a different scaling: smaller early layers, larger later layers.

Changes from train_000006:
- Front channels reduced more aggressively (32→20, 64→40)
- Back channels kept larger (256 stays)
- Rationale: Early layers process larger spatial dims (expensive), later layers
  process 4x4 or smaller (cheap) - so put capacity where it's efficient

Hypothesis: Back-heavy channel distribution optimizes compute vs accuracy tradeoff.
Target: >26% accuracy under 0.060ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BackHeavy5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16 (small channels - large spatial)
            nn.Conv2d(3, 20, kernel_size=3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(20, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(40, 80, kernel_size=3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 4x4 (larger channels - small spatial)
            nn.Conv2d(80, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            # Block 5: 4x4 -> 1x1 (largest channels - smallest spatial)
            nn.Conv2d(160, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return BackHeavy5BlockCNN()


loss_fn = nn.CrossEntropyLoss()