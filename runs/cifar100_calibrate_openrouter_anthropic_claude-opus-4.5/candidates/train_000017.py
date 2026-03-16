"""
Architecture: Efficient 4-block CNN (24→48→96→128 channels with BatchNorm)

Inspiration: train_000001 (25.93%, 0.065ms) used 32→64→128→256 in 4 blocks.
train_000011 (16.95%, 0.042ms) showed that smaller channels with BN work well.
This combines: 4-block depth for accuracy + reduced channels for speed.

Changes from train_000001:
- Reduced channels from 32→64→128→256 to 24→48→96→128
- Kept the same 4-block structure with BatchNorm and MaxPool pattern
- Target: Approach train_000001's ~26% accuracy while staying under 0.055ms

Expected: This should capture the representational power of 4 blocks while
the smaller channel counts keep inference fast.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Efficient4BlockCNN(nn.Module):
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
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 1x1
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Efficient4BlockCNN()


loss_fn = nn.CrossEntropyLoss()