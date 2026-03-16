"""
Architecture: Front-loaded 5-block CNN (32→48→72→108→162)

Inspiration: train_000030 uses uniform 2x scaling (24→48→96→144→192).
This tries front-loading with a wider first layer and slower growth rate
(~1.5x per block) to capture more low-level features early.

Changes from train_000030:
- Front-loaded channels: 32→48→72→108→162 (vs 24→48→96→144→192)
- Starts wider (32 vs 24) but ends narrower (162 vs 192)
- Growth rate ~1.5x instead of ~2x
- Same 5-block structure with pool at every block

Hypothesis: CIFAR-100 has diverse low-level features across 100 classes.
Capturing more features early (wider first layer) might help, even if
the final representation is slightly narrower.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FrontLoaded5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16 (wide start)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 72, kernel_size=3, padding=1),
            nn.BatchNorm2d(72),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(72, 108, kernel_size=3, padding=1),
            nn.BatchNorm2d(108),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(108, 162, kernel_size=3, padding=1),
            nn.BatchNorm2d(162),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(162, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return FrontLoaded5BlockCNN()


loss_fn = nn.CrossEntropyLoss()