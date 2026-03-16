"""
Candidate 22: Narrow 5-Block with Residual at Block 5 (train_000016 + train_000018 hybrid)

Inspiration: train_000016 (0.310 acc, 0.081ms) is the fast Pareto point with
narrow width (32→64→128→256→256). train_000018 (0.335 acc, 0.120ms) showed
that a residual connection at the final same-channel block gives +2.5% accuracy
for free. Combining these: narrow backbone + residual at block 5.

Hypothesis: We should get ~0.31-0.33 accuracy at ~0.08ms, creating a dominant
fast Pareto point. The residual connection at 2x2 spatial with 256 channels
is even cheaper than with 320 channels.

Changes from train_000016:
- Added residual connection around block 5 (256→256, same channels, no projection)
- Kept narrow widths (32→64→128→256→256) for speed
- Same GELU + FC head structure
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NarrowResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: narrow sequential downsampling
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

        # Block 5 with residual: 256→256 at 2x2 spatial
        self.block5_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
        self.block5_bn = nn.BatchNorm2d(256)
        self.block5_act = nn.GELU()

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

        # Residual connection at block 5 (same channels, tiny spatial)
        identity = x
        x = self.block5_conv(x)
        x = self.block5_bn(x)
        x = x + identity
        x = self.block5_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return NarrowResidualClassifier()


loss_fn = nn.CrossEntropyLoss()