"""
Architecture: Optimized 6-block CNN with smoother channel scaling (24→40→64→96→144→192)

Inspiration: train_000021 (26.96%, 0.050ms) used 24→48→96→128→160→192 which
jumps from 24→48 (2x) then 48→96 (2x) then slows down. This tries a more
uniform growth pattern.

Changes from train_000021:
- Smoother channel progression: 24→40→64→96→144→192
- Growth factors: 1.67x → 1.6x → 1.5x → 1.5x → 1.33x (more uniform)
- Same 6-block structure and pooling schedule
- Keeps final channels at 192 for classification capacity

Hypothesis: More uniform channel scaling might allow better feature learning
at each stage. The middle layers (64, 96) process important 8x8 and 4x4
spatial features - giving them appropriate capacity might help.
Target: >27% accuracy under 0.055ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmoothScaling6BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(40, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 4x4 (no pooling)
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            # Block 5: 4x4 -> 2x2
            nn.Conv2d(96, 144, kernel_size=3, padding=1),
            nn.BatchNorm2d(144),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 6: 2x2 -> 1x1
            nn.Conv2d(144, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return SmoothScaling6BlockCNN()


loss_fn = nn.CrossEntropyLoss()