"""
Candidate 21: Pre-activation Double Residual at 2x2 Spatial

Inspiration: train_000018 (0.335 acc, 0.120ms) showed that a single residual
connection at block 5 (320→320, 2x2 spatial) boosted accuracy by +2.5% with
no speed penalty. This candidate stacks TWO pre-activation residual blocks
at 2x2 spatial resolution, using the BN→GELU→Conv ordering known to improve
gradient flow in ResNets (He et al., 2016 identity mappings paper).

Changes from train_000018:
- Two stacked residual blocks at 2x2 spatial (both 320→320)
- Pre-activation ordering (BN→GELU→Conv) for residual blocks
- Same backbone widths (40→80→160→320) and FC head (320→256→100)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential downsampling
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Pre-activation residual block 5: 320→320 at 2x2 spatial
        self.res5_bn = nn.BatchNorm2d(320)
        self.res5_act = nn.GELU()
        self.res5_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        # Pre-activation residual block 6: 320→320 at 2x2 spatial
        self.res6_bn = nn.BatchNorm2d(320)
        self.res6_act = nn.GELU()
        self.res6_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(320)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-activation residual block 5
        identity = x
        x = self.res5_bn(x)
        x = self.res5_act(x)
        x = self.res5_conv(x)
        x = x + identity

        # Pre-activation residual block 6
        identity = x
        x = self.res6_bn(x)
        x = self.res6_act(x)
        x = self.res6_conv(x)
        x = x + identity

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return DoubleResidualClassifier()


loss_fn = nn.CrossEntropyLoss()