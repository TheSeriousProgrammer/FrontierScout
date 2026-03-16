"""
Architecture: Wider CNN with BatchNorm and fewer pooling operations

Inspiration: train_000001 worked well but may be losing spatial information
too quickly with 3 pooling layers. This version uses wider channels and
pools less aggressively while adding an extra conv to compensate.

Changes from train_000001:
- Increased channel widths (48, 96, 192, 256)
- Only 2 pooling operations (32->16->8 instead of 32->16->8->4)
- Two consecutive conv+BN+ReLU at 8x8 resolution before global pool
- Hypothesis: Preserving spatial resolution longer with wider channels helps
- Expected: Slightly slower but potentially more accurate
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WiderConvBN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 8x8 (no pooling)
            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            # Block 4: 8x8 -> 8x8 (no pooling)
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            # Global pooling and classifier
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return WiderConvBN()


loss_fn = nn.CrossEntropyLoss()