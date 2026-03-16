"""
Candidate 13: Wider CNN pushing for maximum accuracy

Inspiration: train_000006 showed that wider channels (48→384) + FC head
reached 29.6% accuracy. This candidate pushes width further to see if
we can break 30%+ accuracy. We accept slightly higher inference time
(targeting ~0.2ms) in exchange for better accuracy.

Changes from train_000006:
- Even wider channels: 64→128→256→512 (vs 48→96→192→384)
- Larger FC head: 512→384→100
- Added dropout 0.05 before final linear (very light, shouldn't hurt convergence)
- GELU activations for potentially better convergence
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WiderGELUClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(384, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return WiderGELUClassifier()


loss_fn = nn.CrossEntropyLoss()