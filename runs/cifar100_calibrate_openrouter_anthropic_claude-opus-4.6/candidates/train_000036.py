"""
Candidate 36: 28-base + 2 Pre-Act Residuals (Speed Pareto Target)

Inspiration: train_000032 (24-base, 0.319 acc, 0.054ms) and train_000035
(32-base, 0.332 acc, 0.089ms) are both Pareto-optimal. There's a gap between
them. A 28-base model (28→56→112→224) with the proven 2 pre-act residual
recipe should land between them at ~0.325 accuracy and ~0.07ms inference.

Changes from train_000035 (32-base parent):
- Narrower backbone: 28→56→112→224 (was 32→64→128→256)
- Same 2 pre-act residual blocks at 224 channels, 2x2 spatial
- FC head: 224→160→100 (proportionally scaled)
- Added final BN+GELU after residuals (from train_000021's recipe)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpeedParetoModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 28, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(28),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(28, 56, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(56),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(56, 112, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(112),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(112, 224, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(224),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (224→224)
        self.res1_bn = nn.BatchNorm2d(224)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(224, 224, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(224)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(224, 224, kernel_size=3, padding=1, bias=False)

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(224)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(224, 160, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Linear(160, 100),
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

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return SpeedParetoModel()


loss_fn = nn.CrossEntropyLoss()