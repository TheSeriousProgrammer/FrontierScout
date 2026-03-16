"""
Candidate 23: train_000018 with Wider FC Head + Channel Expansion at Block 5

Inspiration: train_000018 (0.335 acc, 0.120ms) is the accuracy champion.
The residual at block 5 works. This candidate tries two tweaks:
1. Expand channels in block 5: 320→384 with a 1x1 projection for the skip
   connection. More features at the final level could help classification.
2. Wider FC head: 384→384→100 to match the expanded feature dim.

The 1x1 projection at 2x2 spatial is extremely cheap (~2.5K FLOPs).
The wider FC adds minimal inference cost.

Changes from train_000018:
- Block 5 expands from 320→384 channels (with 1x1 skip projection)
- FC head: 384→384→100 (wider hidden layer)
- Same backbone structure otherwise
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WiderResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential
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

        # Block 5 with residual + channel expansion: 320→384 at 2x2 spatial
        self.block5_conv = nn.Conv2d(320, 384, kernel_size=3, padding=1, bias=False)
        self.block5_bn = nn.BatchNorm2d(384)
        self.block5_act = nn.GELU()
        # 1x1 projection for skip connection (channel mismatch)
        self.block5_proj = nn.Conv2d(320, 384, kernel_size=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(384, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Linear(384, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Residual with projection at block 5
        identity = self.block5_proj(x)
        x = self.block5_conv(x)
        x = self.block5_bn(x)
        x = x + identity
        x = self.block5_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return WiderResidualClassifier()


loss_fn = nn.CrossEntropyLoss()