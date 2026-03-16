"""
Candidate 6: Wider 4-block CNN with hidden FC layer

Inspiration: train_000005 (Gen 0 winner, 26.9% acc, 0.065ms) proved that
a simple 4-block CNN with BatchNorm is the sweet spot. This candidate
tests whether slightly wider channels (48→96→192→384) and an additional
hidden FC layer (384→256→100) can boost accuracy for the 100-class task
without significantly hurting inference speed.

Changes from train_000005:
- Wider channels: 32→64→128→256 becomes 48→96→192→384
- Added hidden FC layer: 384→256→100 instead of direct 256→100
- Added ReLU + BatchNorm1d in the FC head for better gradient flow
- Kept same 4-block structure with MaxPool
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WiderConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(384, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return WiderConvClassifier()


loss_fn = nn.CrossEntropyLoss()