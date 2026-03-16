"""
Architecture: Optimized 5-block CNN with reduced channels (24→48→96→160→224)

Inspiration: train_000006 achieved best accuracy (26.49%) with 5 conv layers
using 32→64→128→192→256 channels at 0.070ms. This variant uses the same
depth but with reduced channel counts to improve the speed-accuracy tradeoff.

Changes from train_000006:
- Reduced channels from 32→64→128→192→256 to 24→48→96→160→224
- Kept the same 5-layer structure with BatchNorm
- Target: Match or exceed 26% accuracy while reducing inference to ~0.060ms

Hypothesis: The extra depth gives representational power; reduced channels
might not hurt accuracy much while providing meaningful speedup.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Optimized5BlockCNN(nn.Module):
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
            # Block 4: 4x4 -> 4x4 (no pooling, add features)
            nn.Conv2d(96, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            # Block 5: 4x4 -> 1x1 via adaptive pooling
            nn.Conv2d(160, 224, kernel_size=3, padding=1),
            nn.BatchNorm2d(224),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(224, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Optimized5BlockCNN()


loss_fn = nn.CrossEntropyLoss()