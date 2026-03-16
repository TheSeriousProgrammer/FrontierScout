"""
Candidate 35: Mid-Range Pareto Target — 32-base 5-block + 2 Pre-Act Residuals

Inspiration: There's a gap in the Pareto front between train_000028 (0.301, 0.061ms)
and train_000018 (0.335, 0.120ms). The mid-range point train_000016 (0.310, 0.081ms)
uses a 32-base 5-block architecture WITHOUT residuals.

This candidate adds train_000021's proven 2 pre-activation residual blocks to
train_000016's narrow 32-base backbone. At 2x2 spatial with 256 channels, the
residuals should be cheap. This targets ~0.32-0.33 accuracy at ~0.09ms.

Note: train_000022 (0.309, 0.084ms) tried ONE residual on this backbone with
minimal improvement. The hypothesis is that TWO pre-act residuals (the proven
sweet spot from train_000021) will show a bigger benefit.

Changes from parent train_000023 (channel expansion approach):
- Narrower backbone: 32→64→128→256 (was 40→80→160→320)
- Added 5th plain block: 256→256 at 2x2 spatial
- Two pre-act residuals at 256 channels (instead of one expanded residual)
- FC head: 256→192→100
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MidRangeDoubleResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Narrow backbone: 32→64→128→256
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (256→256)
        self.res1_bn = nn.BatchNorm2d(256)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(256)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(256, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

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
    return MidRangeDoubleResidual()


loss_fn = nn.CrossEntropyLoss()