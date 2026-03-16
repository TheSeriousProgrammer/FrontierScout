"""
Candidate 25: Triple Residual at 2x2 Spatial + Slightly Wider Base

Inspiration: train_000018 (0.335 acc, 0.120ms) proved one residual block at
2x2 spatial is powerful. This candidate pushes the "cheap depth at low
resolution" principle further with THREE residual blocks at 2x2 spatial,
plus a slight base width increase (44→88→176→352→352) to give more features.

The key insight: at 2x2 spatial, a 3x3 conv with 352 channels does
352*352*9*4 = ~4.5M FLOPs per residual block, which is tiny compared to
earlier blocks (e.g., block 2 at 16x16 does 88*40*9*256 = ~8.1M FLOPs).
So three residual blocks at 2x2 add less compute than a single early block.

Also uses pre-activation (BN→GELU→Conv) ordering for all three residual
blocks, which should improve gradient flow through the stacked residuals.

Changes from train_000018:
- Three stacked pre-activation residual blocks at 2x2 spatial (352→352)
- Slightly wider base: 44→88→176→352 (was 40→80→160→320)
- Pre-activation ordering for residual blocks
- FC head: 352→280→100
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TripleResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        W = 44  # base width

        # Blocks 1-4: standard sequential downsampling
        self.block1 = nn.Sequential(
            nn.Conv2d(3, W, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(W),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(W, W * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(W * 2),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(W * 2, W * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(W * 4),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(W * 4, W * 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(W * 8),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        C = W * 8  # 352

        # Three pre-activation residual blocks at 2x2 spatial
        self.res_blocks = nn.ModuleList()
        for _ in range(3):
            self.res_blocks.append(nn.ModuleDict({
                'bn': nn.BatchNorm2d(C),
                'act': nn.GELU(),
                'conv': nn.Conv2d(C, C, kernel_size=3, padding=1, bias=False),
            }))

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(C)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(C, 280, bias=False),
            nn.BatchNorm1d(280),
            nn.GELU(),
            nn.Linear(280, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Three pre-activation residual blocks at 2x2 spatial
        for res in self.res_blocks:
            identity = x
            x = res['bn'](x)
            x = res['act'](x)
            x = res['conv'](x)
            x = x + identity

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return TripleResidualClassifier()


loss_fn = nn.CrossEntropyLoss()