"""
Candidate 17: Wider 5-block CNN with larger FC head

Inspiration: train_000015 (0.310 acc, 0.119ms) is the accuracy champion with
40→80→160→320→320 channels. We hypothesize that slightly wider channels
(48→96→192→384→384) combined with a larger FC head (384→320→100) can push
accuracy further while staying under 0.15ms.

The width increase from 40→48 at the first layer is moderate (~20%) and
train_000006 showed that 48-base width works well (0.296 acc). Combined
with the proven 5-block depth from train_000015, this should be a strong
accuracy candidate.

Changes from train_000015:
- Widened channels: 48→96→192→384→384 (was 40→80→160→320→320)
- Larger FC hidden: 384→320→100 (was 320→224→100)
- Same GELU activations and 5-block structure
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Wider5BlockClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 5: 2x2 -> global pool
            nn.Conv2d(384, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(384, 320, bias=False),
            nn.BatchNorm1d(320),
            nn.GELU(),
            nn.Linear(320, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return Wider5BlockClassifier()


loss_fn = nn.CrossEntropyLoss()