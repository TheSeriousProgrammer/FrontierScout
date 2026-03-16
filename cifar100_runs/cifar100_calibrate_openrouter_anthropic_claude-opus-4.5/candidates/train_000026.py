"""
Architecture: 7-block Ultra-Deep CNN with small channels (20→36→64→96→128→160→192)

Inspiration: train_000021 (26.96%, 0.050ms) showed that 6 blocks with reduced
channels is optimal. This extends to 7 blocks to test if more depth continues
to improve accuracy.

Changes from train_000021:
- Added 7th block with progressive channel growth
- Reduced starting channels from 24 to 20
- More gradual channel scaling: 20→36→64→96→128→160→192
- Strategic pooling: pools at blocks 1,2,3,5,6 to maintain spatial hierarchy

Hypothesis: Deeper networks can capture more hierarchical features. With small
channels throughout, we can add depth without excessive inference cost.
Target: >27% accuracy under 0.060ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UltraDeep7BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 20, kernel_size=3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(20, 36, kernel_size=3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(36, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 4x4 (no pooling - feature refinement)
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            # Block 5: 4x4 -> 2x2
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 6: 2x2 -> 2x2 (no pooling - feature refinement)
            nn.Conv2d(128, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            # Block 7: 2x2 -> 1x1
            nn.Conv2d(160, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return UltraDeep7BlockCNN()


loss_fn = nn.CrossEntropyLoss()