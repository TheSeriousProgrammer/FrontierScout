"""
Architecture: Speed-optimized 5-block CNN (20→40→80→120→160)

Inspiration: train_000030 (30.25%, 0.055ms) proved 5-block is optimal.
train_000027 (26.82%, 0.044ms) showed smaller channels can maintain good accuracy.
This targets the speed-accuracy tradeoff between these points.

Changes from train_000030:
- Reduced channels: 20→40→80→120→160 (vs 24→48→96→144→192)
- Same 5-block structure with pool at every block
- ~17% channel reduction should give ~25% inference speedup
- Maintains uniform ~2x scaling pattern

Hypothesis: The 5-block depth is key to accuracy. Reducing channels moderately
should achieve ~27% accuracy at ~0.042ms, filling the Pareto gap.
Target: >27% accuracy under 0.045ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Fast5BlockCNN(nn.Module):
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
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(40, 80, kernel_size=3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(80, 120, kernel_size=3, padding=1),
            nn.BatchNorm2d(120),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(120, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Fast5BlockCNN()


loss_fn = nn.CrossEntropyLoss()