"""
MobileNetV1-plus with SE and h-swish.
- Starts from depthwise-separable baseline; adds SE after depthwise, uses h-swish for smoother nonlinearity.
- Channel progression modestly increased to raise accuracy while keeping depthwise efficiency.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.relu6(x + 3, inplace=True) / 6


class DepthwiseSeparableSE(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            HSwish(),
        )
        squeezed = max(8, in_ch // 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, squeezed, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeezed, in_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            HSwish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = x * self.se(x)
        x = self.pw(x)
        return x


class SmallMobileNetPlus(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            HSwish(),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableSE(24, 32, stride=2),
            DepthwiseSeparableSE(32, 64, stride=2),
            DepthwiseSeparableSE(64, 96, stride=1),
            DepthwiseSeparableSE(96, 160, stride=2),
            DepthwiseSeparableSE(160, 160, stride=1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMobileNetPlus()


loss_fn = nn.CrossEntropyLoss()