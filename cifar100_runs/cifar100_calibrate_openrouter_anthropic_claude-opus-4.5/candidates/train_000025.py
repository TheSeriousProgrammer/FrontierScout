"""
Architecture: 4-block CNN with 1x1 bottleneck convolutions

Inspiration: train_000017 (22.45%, 0.044ms) showed 4-block with 24→48→96→128
is effective. This adds 1x1 convolutions for channel mixing - they're very
fast on CPU and add representational capacity with minimal compute.

Changes from train_000017:
- Added 1x1 conv after each 3x3 conv (bottleneck-style)
- 1x1 convs are extremely fast and add non-linearity + channel mixing
- Kept channel counts similar but with 1x1 expansion

Hypothesis: 1x1 convolutions add depth and representational power with
negligible inference cost, potentially pushing accuracy toward 24-25%.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Bottleneck4BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 24, kernel_size=1),  # 1x1 channel mixing
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 48, kernel_size=1),  # 1x1 channel mixing
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.Conv2d(96, 96, kernel_size=1),  # 1x1 channel mixing
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 1x1
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=1),  # 1x1 channel mixing
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Bottleneck4BlockCNN()


loss_fn = nn.CrossEntropyLoss()