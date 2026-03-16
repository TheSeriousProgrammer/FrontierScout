"""
Candidate 30: Narrow 5-Block + Pre-Act Residual (Mid-Pareto Target)

Inspiration: train_000016 (0.310 acc, 0.081ms) was a narrow 5-block CNN.
train_000022 (0.309 acc, 0.084ms) tried adding a residual at 256 channels
but barely matched train_000016. This candidate uses a slightly wider
backbone (36→72→144→288→288) to give the residual block more capacity,
while staying narrower than train_000021's 40-base. The single pre-act
residual at 288 channels should be more effective than at 256.

Changes from train_000016:
- Width: 36→72→144→288→288 (vs 32→64→128→256→256)
- Added single pre-activation residual at block 5 (288→288, 2x2 spatial)
- Final BN+GELU after residual
- FC head: 288→224→100
Target: ~0.32-0.33 accuracy at ~0.09ms
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NarrowResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Block 1: 32x32 -> 16x16
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 36, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        # Block 2: 16x16 -> 8x8
        self.block2 = nn.Sequential(
            nn.Conv2d(36, 72, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(72),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        # Block 3: 8x8 -> 4x4
        self.block3 = nn.Sequential(
            nn.Conv2d(72, 144, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(144),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        # Block 4: 4x4 -> 2x2
        self.block4 = nn.Sequential(
            nn.Conv2d(144, 288, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(288),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        # Block 5: 288→288 at 2x2 (plain conv, no residual yet)
        self.block5 = nn.Sequential(
            nn.Conv2d(288, 288, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(288),
            nn.GELU(),
        )

        # Pre-activation residual block at 2x2 spatial (288→288)
        self.res_bn = nn.BatchNorm2d(288)
        self.res_act = nn.GELU()
        self.res_conv = nn.Conv2d(288, 288, kernel_size=3, padding=1, bias=False)

        # Final BN + activation
        self.final_bn = nn.BatchNorm2d(288)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(288, 224, bias=False),
            nn.BatchNorm1d(224),
            nn.GELU(),
            nn.Linear(224, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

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
    return NarrowResidualClassifier()


loss_fn = nn.CrossEntropyLoss()