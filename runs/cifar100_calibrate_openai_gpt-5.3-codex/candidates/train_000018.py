"""
Balanced conv pyramid with low-resolution residual refinement plus lightweight channel recalibration.

Inspiration:
- Parent train_000012's strong 4x4 residual-refine tradeoff.
- Parent train_000013's emphasis on richer global discrimination.

Changes added here:
- Uses a slightly stronger 8x8->4x4 channel schedule than the base residual parent.
- Adds a tiny squeeze-excitation style gate only at 4x4 where cost is low.
- Keeps dense conv + BN formulation for CPU-favorable kernels and stable optimization.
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
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class SEGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(8, channels // 8)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x)
        w = self.act(self.fc1(w))
        w = self.gate(self.fc2(w))
        return x * w


class RefineSECNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 32, 1),      # 32x32
            cbr(32, 64, 2),     # 16x16
            cbr(64, 104, 2),    # 8x8
            cbr(104, 136, 2),   # 4x4
        )
        self.refine = LowResResBlock(136)
        self.se = SEGate(136)
        self.tail = cbr(136, 152, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(152, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.se(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return RefineSECNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)