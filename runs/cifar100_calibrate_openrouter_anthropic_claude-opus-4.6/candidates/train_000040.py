"""
Candidate 40: 24-base + 3 Pre-Act Residuals (Ultra-Fast Accuracy Push)

Inspiration: train_000032 (24-base, 2 residuals, 0.319 acc, 0.054ms) is
the fastest Pareto-optimal model with good accuracy. Adding a third residual
block at 192 channels at 2x2 spatial is extremely cheap — only 192*192*9*4
= ~1.3M MACs per residual block.

The "3 residuals hurt" lesson came from train_000025 (44-base, 0.337 vs
train_000021's 0.349), where the model was too wide and possibly undertrained.
At the ultra-narrow 24-base (192 final channels), the third residual adds
negligible parameters (~330K) and might provide the extra representational
capacity this narrow model needs.

Also includes the final BN+GELU after all residuals, which train_000032 had
but is worth ensuring.

Changes from train_000032 (24-base, 2 residuals):
- Added a third pre-act residual block at 192 channels
- Kept final BN+GELU
- FC head: 192→160→100 (slightly wider than train_000032's 192→128→100
  to better serve 100 classes)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UltraFastTripleResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Three pre-activation residual blocks at 2x2 spatial (192→192)
        self.res1_bn = nn.BatchNorm2d(192)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(192)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        self.res3_bn = nn.BatchNorm2d(192)
        self.res3_act = nn.GELU()
        self.res3_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(192)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(192, 160, bias=False),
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
    return UltraFastTripleResidual()


loss_fn = nn.CrossEntropyLoss()