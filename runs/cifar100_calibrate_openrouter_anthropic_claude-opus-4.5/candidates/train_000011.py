"""
Architecture: Minimal CNN with BatchNorm - Speed-focused

Inspiration: The seed model achieves 0.049ms inference but only 12.23% accuracy.
This candidate aims to beat the seed on BOTH metrics by adding BatchNorm (proven
to help significantly) while using fewer channels to keep inference fast.

Changes from seed:
- Reduced channels: 32→48→96 (vs 32→64→160)
- Added BatchNorm2d after each conv layer
- Kept same 3-conv structure with pooling
- Target: Beat seed's 12.23% accuracy AND 0.049ms inference time

Hypothesis: BatchNorm's training benefits will more than compensate for any
slight overhead, while reduced channels will keep inference faster than seed.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MinimalFastCNN(nn.Module):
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
            # Block 3: 8x8 -> 1x1
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(96, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return MinimalFastCNN()


loss_fn = nn.CrossEntropyLoss()