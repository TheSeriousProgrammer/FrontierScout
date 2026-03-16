"""
Fast dense-conv baseline with a minimal 4x4 residual head.

Inspiration:
- Prior fast strided CNN variants from earlier generations.
- Parent train_000019/000014 lessons that dense 3x3 conv stacks are robust on CPU.

Changes added here:
- Keeps channel sizes conservative for latency.
- Adds only one lightweight residual refinement at 4x4 for extra capacity.
- Uses direct GAP classifier to minimize head overhead.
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


class TinyResidualHead(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class FastRefineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            cbr(3, 28, 1),      # 32x32
            cbr(28, 48, 2),     # 16x16
            cbr(48, 72, 2),     # 8x8
            cbr(72, 96, 2),     # 4x4
        )
        self.refine = TinyResidualHead(96)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(96, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.refine(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return FastRefineCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)