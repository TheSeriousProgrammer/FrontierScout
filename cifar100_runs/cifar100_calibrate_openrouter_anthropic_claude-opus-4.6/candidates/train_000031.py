"""
Candidate 31: train_000021 Faithful Reproduction + FC Dropout

Inspiration: train_000021 (0.349, 0.137ms) is the accuracy champion across all
generations. Every architectural modification attempted (SE, bottleneck, dual pooling, 
channel expansion, triple residual, label smoothing) has made it WORSE. 

This candidate reproduces train_000021's exact architecture (40→80→160→320 backbone 
with 2 pre-activation residual blocks at 2x2 spatial, GELU, FC 320→256→100) but adds
a single Dropout(0.15) before the final linear layer. Dropout hasn't been tested on 
the accuracy champion specifically. The hypothesis is that mild dropout on the 100-class
output head may reduce overfitting without significantly hurting convergence.

Changes from train_000021 (via parent train_000018):
- Adopted train_000021's proven 2 pre-activation residual blocks (BN→GELU→Conv)
- Added Dropout(0.15) before final linear layer only
- FC head: 320→256→100 with dropout
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PreActResidualAccuracyChampion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential (40-base)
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

        # Two pre-activation residual blocks at 2x2 spatial (320→320)
        self.res1_bn = nn.BatchNorm2d(320)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(320)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 100),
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
    return PreActResidualAccuracyChampion()


loss_fn = nn.CrossEntropyLoss()