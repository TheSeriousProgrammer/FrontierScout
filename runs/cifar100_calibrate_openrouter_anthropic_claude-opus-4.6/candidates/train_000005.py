"""
Candidate 5: Ultra-minimal BatchNorm CNN (fastest possible while beating parent)

Inspiration: The parent is extremely fast (0.05ms) but only 12.1% accuracy.
This candidate aims to be the safest bet - minimal changes that should
reliably beat the parent on accuracy while keeping inference very fast.

Changes from parent:
- Added BatchNorm2d after each conv (the single most impactful change)
- Added one extra conv layer for more capacity
- Slightly wider final layer
- Kept model very small and simple for minimal inference overhead
- Uses bias=False with BatchNorm (standard practice)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FastConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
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
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return FastConvClassifier()


loss_fn = nn.CrossEntropyLoss()