"""
Fast strided Conv-BN-ReLU backbone with a single low-resolution bottleneck refinement.

Inspiration:
- Parent train_000015 for strong CPU-friendly dense conv speed.
- Parent train_000012 for the idea that 4x4 refinement is cheap and accuracy-positive.

Changes added here:
- Keeps an aggressive strided pyramid similar to the fastest parent.
- Replaces a plain late stage with one compact bottleneck residual refinement at 4x4.
- Uses a modestly widened classifier input to recover class separation with limited latency impact.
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


class BottleneckRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = channels // 2
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.act(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        return self.act(x + y)


class FastRefineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 30, 1),     # 32x32
            cbr(30, 56, 2),    # 16x16
            cbr(56, 84, 2),    # 8x8
            cbr(84, 108, 2),   # 4x4
        )
        self.refine = BottleneckRefine(108)
        self.tail = cbr(108, 120, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(120, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return FastRefineCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)