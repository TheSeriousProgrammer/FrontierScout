"""
Architecture: Optimized 4-block CNN targeting mid-range Pareto (28→56→112→160)

Inspiration: train_000017 (22.45%, 0.044ms) used 4 blocks with 24→48→96→128.
train_000021 (26.96%, 0.050ms) showed 6 blocks excel. This targets the gap
between them with an enhanced 4-block design.

Changes from train_000017:
- Increased channels: 24→48→96→128 becomes 28→56→112→160
- More capacity in final layers where spatial is small (cheap compute)
- Keep 4-block structure for speed advantage over 6-block

Hypothesis: A well-tuned 4-block model might hit ~24-25% at ~0.040ms, filling
a gap in the Pareto frontier between train_000017 and train_000021.
Target: >24% accuracy under 0.045ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Enhanced4BlockCNN(nn.Module):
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
            # Block 4: 4x4 -> 1x1
            nn.Conv2d(112, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Enhanced4BlockCNN()


loss_fn = nn.CrossEntropyLoss()