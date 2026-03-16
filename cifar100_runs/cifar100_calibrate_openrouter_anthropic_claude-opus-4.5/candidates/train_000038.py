"""
Architecture: Fast 4-block CNN (18→36→72→108)

Inspiration: train_000019 (14.11%, 0.022ms) with 3-blocks and train_000033 
(27.04%, 0.038ms) with 5-blocks. This explores the gap with a lean 4-block 
architecture targeting ~20-22% accuracy at ~0.030ms.

Changes from train_000019:
- Added 4th block for more depth (4 vs 3 blocks)
- Small channels: 18→36→72→108 (conservative growth)
- Target: Fill the Pareto gap between ultra-fast and mid-range

Hypothesis: 4-block depth should achieve significantly higher accuracy than 
3-block while remaining much faster than 5-block variants.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Fast4BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 18, kernel_size=3, padding=1),
            nn.BatchNorm2d(18),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(18, 36, kernel_size=3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(36, 72, kernel_size=3, padding=1),
            nn.BatchNorm2d(72),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 1x1
            nn.Conv2d(72, 108, kernel_size=3, padding=1),
            nn.BatchNorm2d(108),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(108, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Fast4BlockCNN()


loss_fn = nn.CrossEntropyLoss()