"""
Candidate 11: FC Head on Original Width (train_000005 backbone + train_000006 head)

Inspiration: train_000005 (0.269 acc, 0.065ms) is the speed champion with
32→64→128→256 channels. train_000006 (0.296 acc, 0.137ms) got best accuracy
with wider 48→384 channels AND an FC hidden layer head.

Hypothesis: The FC head with BN1d was the key insight from train_000006,
not just the width increase. By adding the FC head to train_000005's
original-width backbone, we can get most of the accuracy gain while
keeping inference much closer to 0.065ms.

Changes from train_000005:
- Added hidden FC layer: 256→192→100 with BN1d + ReLU (instead of direct 256→100)
- Kept original width (32→64→128→256) for speed
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FCHeadConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FCHeadConvClassifier()


loss_fn = nn.CrossEntropyLoss()