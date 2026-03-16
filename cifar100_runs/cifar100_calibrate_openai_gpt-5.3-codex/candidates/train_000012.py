"""
Strided Conv-BN-ReLU pyramid with a single low-resolution residual refinement block.

Inspiration:
- Parent train_000007's efficient shallow backbone.
- Residual learning idea applied only at 4x4 to keep overhead small.

Changes added here:
- Maintains fast strided downsampling front-end.
- Inserts one residual 3x3-3x3 block at 4x4 where compute is cheap.
- Aims to improve feature refinement and class discrimination without adding
  many high-resolution operations.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class LowResResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act(y)
        y = self.conv2(y)
        y = self.bn2(y)
        return self.act(x + y)


class ShallowResRefineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 32, 1),     # 32x32
            cbr(32, 64, 2),    # 16x16
            cbr(64, 96, 2),    # 8x8
            cbr(96, 128, 2),   # 4x4
        )
        self.refine = LowResResBlock(128)
        self.tail = cbr(128, 144, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(144, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return ShallowResRefineCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)