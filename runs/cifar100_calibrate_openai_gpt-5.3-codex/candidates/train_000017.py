"""
Ultra-compact latency-first strided CNN with cheap late 1x1 projection and dual pooling fusion.

Inspiration:
- Parent train_000015's very fast dense 3x3 stack.
- Prior lesson that reducing operator count and keeping dense kernels helps CPU latency.

Changes added here:
- Drops one expensive late 3x3 stage and uses a 1x1 projection at 4x4.
- Fuses average and max pooled descriptors by summation for slightly richer global summary.
- Keeps channel sizes conservative for speed while preserving CIFAR-100 capacity.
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


def cbr1(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class FastProjCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            cbr3(3, 24, 1),     # 32x32
            cbr3(24, 48, 2),    # 16x16
            cbr3(48, 76, 2),    # 8x8
            cbr3(76, 104, 2),   # 4x4
            cbr1(104, 120),     # 4x4
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Linear(120, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avg_pool(x) + self.max_pool(x)
        x = x.flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return FastProjCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)