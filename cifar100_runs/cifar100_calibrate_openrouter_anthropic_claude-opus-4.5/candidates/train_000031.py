"""
Architecture: Enhanced 5-block CNN with larger uniform scaling (28→56→112→168→224)

Inspiration: train_000030 (30.25%, 0.055ms) achieved breakthrough accuracy with
5-block uniform scaling 24→48→96→144→192. This version scales up channels
by ~17% to push accuracy higher.

Changes from train_000030:
- Increased channels: 28→56→112→168→224 (vs 24→48→96→144→192)
- Maintained uniform ~2x scaling pattern that proved successful
- Same 5-block structure with pool at every block
- Slightly larger final layer (224 vs 192)

Hypothesis: The 5-block structure is optimal depth. Increasing channels moderately
should improve accuracy while keeping inference under 0.065ms.
Target: >31% accuracy under 0.065ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Enhanced5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 28, kernel_size=3, padding=1),
            nn.BatchNorm2d(28),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(28, 56, kernel_size=3, padding=1),
            nn.BatchNorm2d(56),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(56, 112, kernel_size=3, padding=1),
            nn.BatchNorm2d(112),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(112, 168, kernel_size=3, padding=1),
            nn.BatchNorm2d(168),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(168, 224, kernel_size=3, padding=1),
            nn.BatchNorm2d(224),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(224, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Enhanced5BlockCNN()


loss_fn = nn.CrossEntropyLoss()