"""
Candidate 20: 5-block CNN with learned 2x2 conv pooling and two-layer FC head

Inspiration: train_000015 (0.310 acc, 0.119ms) showed 5 blocks work well.
Instead of AdaptiveAvgPool2d at the end, we use a Conv2d(k=2, pad=0) to
learn the final spatial reduction from 2x2→1x1. This is a learnable pooling
operation that can be more expressive than simple averaging.

Additionally, we try a two-layer FC head (320→256→160→100) to give the
classifier more capacity for the 100-class problem. Each FC layer is cheap
compared to conv layers.

Also uses both MaxPool2d and AdaptiveAvgPool as a concat (max+avg global pool)
for richer feature aggregation — a common trick from SENet/EfficientNet.

Changes from train_000015:
- Replaced AdaptiveAvgPool with learned Conv2d(k=2) for 2x2→1x1 reduction
- Two-layer FC head: 320→256→160→100
- GELU throughout
- Same width pattern: 40→80→160→320→320
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LearnedPool5BlockClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 5: 2x2 -> 2x2 (feature refinement)
            nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),

            # Learned pooling: 2x2 -> 1x1 via conv
            nn.Conv2d(320, 320, kernel_size=2, padding=0, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 160, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return LearnedPool5BlockClassifier()


loss_fn = nn.CrossEntropyLoss()