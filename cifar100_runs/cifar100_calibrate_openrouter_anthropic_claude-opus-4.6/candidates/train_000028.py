"""
Candidate 28: Ultra-Fast + Single Pre-Act Residual (Speed Pareto Target)

Inspiration: train_000024 (0.277 acc, 0.049ms) is the speed champion with
a lean 4-block CNN (24→48→96→192). train_000021 showed that pre-activation
residuals at 2x2 spatial are the most impactful accuracy booster. This
candidate adds ONE pre-activation residual block (192→192) at 2x2 to the
ultra-fast backbone. At 192 channels and 2x2 spatial, this adds minimal
inference cost but should meaningfully boost accuracy.

Changes from train_000024:
- Added a single pre-activation residual block (192→192) at 2x2 spatial
- Added final BN+GELU after residual
- Same ultra-narrow backbone: 24→48→96→192
- Same FC head: 192→128→100
Target: >0.29 accuracy at <0.06ms
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UltraFastResidualClassifier(nn.Module):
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

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Pre-activation residual block at 2x2 spatial (192→192)
        self.res_bn = nn.BatchNorm2d(192)
        self.res_act = nn.GELU()
        self.res_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        # Final BN + activation
        self.final_bn = nn.BatchNorm2d(192)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(192, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)

        # Pre-activation residual
        identity = x
        x = self.res_bn(x)
        x = self.res_act(x)
        x = self.res_conv(x)
        x = x + identity

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return UltraFastResidualClassifier()


loss_fn = nn.CrossEntropyLoss()