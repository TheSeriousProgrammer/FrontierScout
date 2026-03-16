"""
ConvMixer with channel attention and lightweight residual scale.
- Inspired by ConvMixer; adds SE-style gating inside the depthwise path for better channel salience.
- Uses a slightly narrower width but more blocks to boost accuracy with modest cost.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SE(nn.Module):
    def __init__(self, ch: int, reduction: int = 6) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class ConvMixerBlock(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=kernel_size, padding=kernel_size // 2, groups=ch, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(ch),
            SE(ch),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dw(x)
        x = self.pw(x)
        return x


class SmallConvMixerAttn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        width = 88
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(width),
        )
        self.blocks = nn.Sequential(
            ConvMixerBlock(width, kernel_size=5),
            ConvMixerBlock(width, kernel_size=5),
            ConvMixerBlock(width, kernel_size=5),
            ConvMixerBlock(width, kernel_size=5),
            ConvMixerBlock(width, kernel_size=5),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallConvMixerAttn()


loss_fn = nn.CrossEntropyLoss()