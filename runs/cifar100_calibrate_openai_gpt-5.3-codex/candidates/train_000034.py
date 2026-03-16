"""
Conv-only refined baseline focused on CPU-friendly dense operations.

Inspiration:
- Parent train_000023's pure-conv success with low-res residual refinement.
- Earlier lessons showing dense 3x3 conv stacks are often better CPU kernels than many micro-ops.

Changes added here:
- Slightly rebalanced channel progression for stronger 8x8/4x4 features.
- Uses two lightweight residual refine blocks at 4x4 for extra nonlinearity.
- Keeps plain GAP + linear head for stable optimization and low overhead.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class ConvRefineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 36, 1),
            cbr(36, 64, 2),
            cbr(64, 96, 2),
            cbr(96, 128, 2),
        )
        self.refine = nn.Sequential(
            ResidualConvBlock(128),
            ResidualConvBlock(128),
        )
        self.tail = cbr(128, 152, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(152, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ConvRefineCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)