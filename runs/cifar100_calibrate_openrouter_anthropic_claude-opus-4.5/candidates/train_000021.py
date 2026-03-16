"""
Architecture: Deep 6-block CNN with reduced channels (24→48→96→128→160→192)

Inspiration: train_000006 (26.49%, 0.070ms) showed 5 blocks work well.
train_000020 proved that reduced channels maintain accuracy while being faster.
This extends to 6 blocks to push accuracy higher while keeping channels small.

Changes from train_000006:
- Added 6th block with progressive channel growth
- Reduced channels throughout: 32→64→128→192→256 becomes 24→48→96→128→160→192
- More aggressive pooling schedule to keep spatial dims small

Hypothesis: Deeper networks with smaller channels can capture more complex
patterns while staying efficient. Targeting >27% accuracy under 0.080ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Deep6BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 4x4 (no pooling)
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # Block 5: 4x4 -> 2x2
            nn.Conv2d(128, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 6: 2x2 -> 1x1
            nn.Conv2d(160, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Deep6BlockCNN()


loss_fn = nn.CrossEntropyLoss()