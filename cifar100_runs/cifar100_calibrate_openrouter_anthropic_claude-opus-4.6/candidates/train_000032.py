"""
Candidate 32: Ultra-Fast + Two Pre-Act Residuals at 192 channels

Inspiration: train_000028 (0.301, 0.061ms) proved that adding a single pre-act
residual to the ultra-fast 24→48→96→192 backbone boosts accuracy from 0.277 to 0.301
with minimal inference cost. train_000021 (0.349, 0.137ms) proved that TWO pre-act
residuals is the sweet spot.

This candidate adds a second pre-act residual block at 192 channels to the ultra-fast
backbone. At 2x2 spatial with 192 channels, each residual block is very cheap. This
should push accuracy toward 0.31+ while staying under 0.07ms, potentially creating
a new Pareto point between train_000028 and train_000016.

Changes from parent train_000024 (ultra-fast):
- Added 5th block (192→192) with pre-act residual (matching train_000028)
- Added a SECOND pre-act residual block at 192 channels
- Used GELU instead of default (proven beneficial with 5+ blocks)
- FC head: 192→160→100 (slightly wider hidden layer than parent's 128)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UltraFastDoubleResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Ultra-fast backbone: 24→48→96→192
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

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (192→192)
        self.res1_bn = nn.BatchNorm2d(192)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(192)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(192, 160, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)

        # Pre-act residual block 1
        identity = x
        x = self.res1_bn(x)
        x = self.res1_act(x)
        x = self.res1_conv(x)
        x = x + identity

        # Pre-act residual block 2
        identity = x
        x = self.res2_bn(x)
        x = self.res2_act(x)
        x = self.res2_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return UltraFastDoubleResidual()


loss_fn = nn.CrossEntropyLoss()