"""
Architecture: VGG-style Double Conv Blocks

Inspiration: VGG networks use 2 conv layers before each pooling, which allows
learning more complex features at each resolution. Previous attempts at depth
showed promise (train_000006), so this tries a different depth strategy.

Changes from train_000001:
- 2 conv layers per block before pooling (VGG-style)
- Only 3 blocks total (6 conv layers) to keep inference manageable
- Channel progression: 32→32 → 64→64 → 128→128
- Target: Better accuracy through richer per-resolution features

Hypothesis: Two convolutions at each spatial resolution can capture more
complex patterns than a single conv, potentially improving accuracy without
the full cost of doubling depth.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VGGStyleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16 (2 convs)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8 (2 convs)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4 (2 convs)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Global pooling
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return VGGStyleCNN()


loss_fn = nn.CrossEntropyLoss()