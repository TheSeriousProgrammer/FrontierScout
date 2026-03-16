"""
Candidate 10: Conservative safe bet — minimal tweak to the Gen 0 winner

Inspiration: train_000005 (Gen 0 winner, 26.9% acc, 0.065ms). This is
the safest candidate: nearly identical to the winner but with two small
improvements that should help without hurting inference speed much:

Changes from train_000005:
- Slightly wider: 32→64→128→256 becomes 40→80→160→320 (25% more channels)
- Added small dropout (0.1) before final linear layer to reduce overfitting
  on 100 classes
- Otherwise identical architecture — same 4 blocks with BN + MaxPool
- This is the "insurance" candidate to ensure we beat the parent
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SafeConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(320, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return SafeConvClassifier()


loss_fn = nn.CrossEntropyLoss()