"""
Pure-convolution balanced model with low-resolution residual bottleneck refinement.

Inspiration:
- Parent train_000019's strong dense-conv backbone and low-res refinement idea.
- Parent train_000014's lesson that simple dense kernels are CPU-friendly.

Changes added here:
- Uses a slightly reallocated channel pyramid for stronger 8x8/4x4 representation.
- Adds a residual bottleneck block at 4x4 to increase nonlinearity without large spatial cost.
- Keeps a plain GAP + linear classifier for optimization stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr3(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class BottleneckRefine(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ConvBalancedCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr3(3, 32, 1),      # 32x32
            cbr3(32, 64, 2),     # 16x16
            cbr3(64, 104, 2),    # 8x8
            cbr3(104, 136, 2),   # 4x4
        )
        self.refine = BottleneckRefine(channels=136, hidden=104)
        self.tail = cbr3(136, 160, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ConvBalancedCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)