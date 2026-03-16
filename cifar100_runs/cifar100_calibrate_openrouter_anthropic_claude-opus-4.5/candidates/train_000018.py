"""
Architecture: 3-block CNN with seed-inspired channels + BatchNorm (32→64→128)

Inspiration: The original seed used 32→64→160 without BatchNorm and achieved
12.23% at 0.049ms. train_000011 showed BatchNorm is transformative for accuracy.
This uses channels closer to seed but with BatchNorm, expecting strong results.

Changes from train_000011:
- Increased channels from 24→48→96 to 32→64→128
- Same 3-block Conv+BN+ReLU+Pool structure
- Target: ~0.048-0.052ms with ~19-22% accuracy

Hypothesis: The 32→64 early channels should provide richer feature extraction
than train_000011's 24→48, while staying faster than 4-block architectures.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SeedInspiredBNCNN(nn.Module):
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
            # Block 3: 8x8 -> 1x1
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return SeedInspiredBNCNN()


loss_fn = nn.CrossEntropyLoss()