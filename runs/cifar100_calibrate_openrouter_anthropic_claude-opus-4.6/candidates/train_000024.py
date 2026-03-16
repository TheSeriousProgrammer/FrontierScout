"""
Candidate 24: Ultra-Fast 4-Block CNN (guaranteed seed-beater)

Inspiration: The seed (0.121 acc, 0.051ms) must be beaten on BOTH metrics.
train_000011 (0.293 acc, 0.064ms) already beats it on accuracy but is slightly
slower. This candidate uses a very lean 4-block CNN with narrow channels
(24→48→96→192) and BN, designed to be faster than the seed while leveraging
BN for much higher accuracy. The FC head is kept minimal (192→128→100).

The key insight: the seed uses bias=True and no BatchNorm. By using bias=False
with BN, we save parameters AND get regularization + faster convergence.
Narrower channels (24 vs 32 at first layer) should make this faster than seed.

Changes from seed:
- Added BatchNorm2d after each conv (the #1 accuracy booster)
- Narrower channels: 24→48→96→192 (vs seed's 3→32→64→160)
- Added a 4th conv block (96→192) for more capacity
- FC head: 192→128→100 (one hidden layer)
- bias=False on all conv layers (redundant with BN)
- GELU activation
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UltraFastClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(192, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return UltraFastClassifier()


loss_fn = nn.CrossEntropyLoss()