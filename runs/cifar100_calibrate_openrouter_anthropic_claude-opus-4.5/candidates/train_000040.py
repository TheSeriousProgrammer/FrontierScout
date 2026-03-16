"""
Architecture: Strided-conv 5-block CNN (24→48→96→144→192)

Inspiration: train_000030 (30.25%, 0.055ms) uses MaxPool2d for all downsampling.
This replaces MaxPool with stride-2 convolutions in blocks 2-4, which can be 
faster on some hardware while potentially learning better downsampling.

Changes from train_000030:
- Blocks 2-4: stride=2 conv instead of stride=1 conv + MaxPool
- Block 1 and 5 keep original structure (MaxPool/AdaptiveAvgPool)
- Same channel pattern: 24→48→96→144→192
- Reduces total operations by merging conv+pool

Hypothesis: Strided convolutions learn task-specific downsampling rather than
fixed max pooling. This might improve accuracy while maintaining or improving
inference speed by reducing the number of operations.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class StridedConv5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16 (keep MaxPool for first block)
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8 (strided conv)
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            # Block 3: 8x8 -> 4x4 (strided conv)
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            # Block 4: 4x4 -> 2x2 (strided conv)
            nn.Conv2d(96, 144, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(144),
            nn.ReLU(),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(144, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return StridedConv5BlockCNN()


loss_fn = nn.CrossEntropyLoss()