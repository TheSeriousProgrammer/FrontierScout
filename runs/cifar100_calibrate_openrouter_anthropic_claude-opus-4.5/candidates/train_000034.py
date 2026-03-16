"""
Architecture: 6-block CNN with uniform scaling inspired by train_000030

Inspiration: train_000030 (30.25%, 0.055ms) proved uniform scaling works.
train_000021 (26.96%, 0.050ms) showed 6-block can be fast.
This applies train_000030's uniform scaling philosophy to 6 blocks.

Changes from train_000021:
- Applied uniform ~1.5-2x channel scaling: 20→40→80→120→160→200
- Smaller starting channels (20 vs 24) to compensate for extra block
- Maintained pool at every block for consistent spatial reduction
- More gradual channel growth than train_000021's pattern

Hypothesis: 6 blocks with smaller, uniformly-scaled channels might achieve
better accuracy than 5 blocks while maintaining similar inference time.
The additional depth provides more representational power.
Target: >30% accuracy under 0.055ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Uniform6BlockCNN(nn.Module):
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
            # Block 5: 2x2 -> 1x1 (no pool, use conv)
            nn.Conv2d(120, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            # Block 6: at 2x2 spatial
            nn.Conv2d(160, 200, kernel_size=3, padding=1),
            nn.BatchNorm2d(200),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(200, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Uniform6BlockCNN()


loss_fn = nn.CrossEntropyLoss()