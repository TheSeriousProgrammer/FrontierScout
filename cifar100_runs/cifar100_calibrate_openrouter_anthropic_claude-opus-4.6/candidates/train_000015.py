"""
Candidate 15: 5-block CNN with GELU and FC head (moderate width)

Inspiration: Previous experiments showed that depth hurts with double convs
per block, but we haven't tried adding a SINGLE additional block at the end.
A 5th block operating on 4x4→2x2 spatial resolution adds very minimal compute
(only 2x2 feature maps) but gives an extra level of abstraction.

Combined with GELU activations (from the fast CIFAR-10 paper) and the proven
FC head from train_000006.

Width is kept moderate (40→80→160→320→320) to balance speed and accuracy.
The 5th block at 2x2 spatial is extremely cheap computationally.

Changes from train_000006:
- Added 5th conv block at low spatial resolution (very cheap)
- GELU activations
- Slightly adjusted widths (40→80→160→320→320)
- 5th block adds capacity at negligible compute cost
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FiveBlockClassifier(nn.Module):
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

            # Block 5: 2x2 -> global pool (extremely cheap at 2x2 spatial)
            nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(320, 224, bias=False),
            nn.BatchNorm1d(224),
            nn.GELU(),
            nn.Linear(224, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FiveBlockClassifier()


loss_fn = nn.CrossEntropyLoss()