"""
Architecture: Deeper CNN with BatchNorm (4 conv blocks + 1 extra conv)

Inspiration: train_000001 achieved best tradeoff with BatchNorm. This extends
that pattern by adding one more convolutional block to increase model capacity.

Changes from train_000001:
- Added a 5th convolutional layer (256->320 channels) before global pooling
- Kept the same BatchNorm + ReLU pattern throughout
- Hypothesis: More depth with BN might capture finer-grained features for CIFAR-100's 100 classes
- Expected: Small inference time increase, hopefully meaningful accuracy boost
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeeperConvBN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 4x4 (no pooling, just more features)
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            # Block 5: 4x4 -> 1x1 via adaptive pooling
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return DeeperConvBN()


loss_fn = nn.CrossEntropyLoss()