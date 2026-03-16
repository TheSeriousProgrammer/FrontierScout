"""
Candidate 9: Lightweight Squeeze-Excitation (SE) attention blocks

Inspiration: train_000005 (Gen 0 winner, 26.9% acc, 0.065ms). SE blocks
add channel attention with minimal compute: global avg pool -> FC reduce
-> ReLU -> FC expand -> Sigmoid -> scale. This helps the model focus on
the most informative channels.

Changes from train_000005:
- Added SE blocks (reduction=4) after each conv+BN+ReLU
- Kept same channel widths: 32→64→128→256
- SE adds only ~2 small FC layers per block (negligible params/FLOPS)
- Structure otherwise identical to winning parent
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block with given reduction ratio."""
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SEConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.se1 = SEBlock(32, reduction=4)
        self.pool1 = nn.MaxPool2d(2)

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.se2 = SEBlock(64, reduction=4)
        self.pool2 = nn.MaxPool2d(2)

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.se3 = SEBlock(128, reduction=4)
        self.pool3 = nn.MaxPool2d(2)

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.se4 = SEBlock(256, reduction=4)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.se1(self.block1(x)))
        x = self.pool2(self.se2(self.block2(x)))
        x = self.pool3(self.se3(self.block3(x)))
        x = self.se4(self.block4(x))
        return self.head(x)


def build_model() -> nn.Module:
    return SEConvClassifier()


loss_fn = nn.CrossEntropyLoss()