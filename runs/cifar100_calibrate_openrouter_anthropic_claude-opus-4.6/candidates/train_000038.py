"""
Candidate 38: 36-base 4-Block + 2 Pre-Act Residuals (Mid-High Accuracy Target)

Inspiration: There's a gap between train_000035 (0.332, 0.089ms) and
train_000021 (0.349, 0.137ms). A 36-base model sits between 32-base and
40-base in width and should target ~0.34 accuracy at ~0.10-0.11ms.

Previous attempt with 36-base (train_000030: 0.257, 0.111ms) used a 5-block
plain architecture WITHOUT residuals and WITH a narrow backbone that failed.
This candidate uses only 4 downsampling blocks (like train_000021) with
2 pre-act residuals, plus the final BN+GELU trick. The key difference from
train_000030 is: (a) 4 blocks not 5, (b) 2 pre-act residuals, (c) wider
final channels (288 vs 288 but different structure).

Changes from train_000021 (40-base parent):
- Slightly narrower: 36→72→144→288 (was 40→80→160→320)
- Same 2 pre-act residual blocks at 2x2 spatial (288 channels)
- Same final BN+GELU after residuals
- FC head: 288→224→100 (proportionally scaled)
- Should be faster with slightly less accuracy, aiming for better reliability
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MidHighAccuracyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 36, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(36, 72, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(72),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(72, 144, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(144),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(144, 288, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(288),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (288→288)
        self.res1_bn = nn.BatchNorm2d(288)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(288, 288, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(288)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(288, 288, kernel_size=3, padding=1, bias=False)

        # Final BN + activation after residuals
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
    return MidHighAccuracyModel()


loss_fn = nn.CrossEntropyLoss()