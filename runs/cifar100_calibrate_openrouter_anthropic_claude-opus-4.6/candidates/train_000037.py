"""
Candidate 37: 32-base + 3 Pre-Act Residuals (Accuracy Push on Reliable Base)

Inspiration: train_000035 (32-base, 2 residuals, 0.332 acc, 0.089ms) is
the most reliable mid-range Pareto point. The "3 residuals hurt" lesson came
from train_000025 (44-base, 0.337), but 44-base was shown to be too wide and
unreliable. At the proven 32-base width, a third residual may still help since
the model has fewer parameters to train overall.

At 2x2 spatial with 256 channels, each residual block adds only 256*256*3*3*4
= ~2.4M MACs — trivial compared to the backbone.

Changes from train_000035:
- Added a third pre-act residual block at 256 channels, 2x2 spatial
- Added final BN+GELU after all residuals (from train_000021's recipe)
- FC head unchanged: 256→192→100
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TripleResidual32Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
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

        # Three pre-activation residual blocks at 2x2 spatial (256→256)
        self.res1_bn = nn.BatchNorm2d(256)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(256)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.res3_bn = nn.BatchNorm2d(256)
        self.res3_act = nn.GELU()
        self.res3_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(256)
        self.final_act = nn.GELU()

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

        # Pre-act residual block 3
        identity = x
        x = self.res3_bn(x)
        x = self.res3_act(x)
        x = self.res3_conv(x)
        x = x + identity

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return TripleResidual32Base()


loss_fn = nn.CrossEntropyLoss()