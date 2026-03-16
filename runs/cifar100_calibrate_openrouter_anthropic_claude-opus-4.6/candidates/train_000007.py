"""
Candidate 7: Double conv in early blocks for richer features

Inspiration: train_000005 (Gen 0 winner, 26.9% acc, 0.065ms). VGG showed
that stacking two 3x3 convs before pooling gives a 5x5 effective receptive
field with fewer parameters. However, Gen 0 showed too many layers hurt.

Compromise: add a second conv only in blocks 1 and 2 (where spatial dims
are larger), keeping blocks 3-4 single-conv. Total: 6 convs (vs 4 in parent).

Changes from train_000005:
- Blocks 1 and 2 each have two conv+BN+ReLU before MaxPool
- Blocks 3 and 4 remain single conv (to limit inference cost)
- Channel widths kept same as parent: 32→64→128→256
- Total 6 conv layers instead of 4
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16 (double conv)
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8 (double conv)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4 (single conv)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool (single conv)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return DoubleConvClassifier()


loss_fn = nn.CrossEntropyLoss()