"""
Candidate 18: 5-block CNN with residual connection at final block

Inspiration: train_000015 (0.310 acc, 0.119ms) is the accuracy champion.
Previous experiments showed residual connections hurt when applied broadly
(train_000002 was slow and less accurate), but a SINGLE skip connection
at the very end (block 5, 2x2 spatial, same channels 320→320) is extremely
cheap and could help gradient flow to the deepest layer.

This is a surgical application of the residual principle: only where channels
already match (320→320) and spatial is tiny (2x2), so no projection needed.

Changes from train_000015:
- Added residual connection around block 5 only (320→320, no projection needed)
- Slightly wider FC head: 320→256→100 (was 320→224→100)
- Same GELU activations and width pattern
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualFinalBlockClassifier(nn.Module):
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
        # Block 5 with residual: 320→320 at 2x2 spatial
        self.block5_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)
        self.block5_bn = nn.BatchNorm2d(320)
        self.block5_act = nn.GELU()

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
    return ResidualFinalBlockClassifier()


loss_fn = nn.CrossEntropyLoss()