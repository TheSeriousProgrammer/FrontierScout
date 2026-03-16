"""
ConvMixer-style lightweight model.
- Patch embedding with stride-2 conv reduces resolution early.
- Repeated depthwise conv + pointwise conv blocks mix spatial and channel info efficiently.
- GELU activations and batch norms for stability; global pooling for a small head.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvMixerBlock(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.dwconv = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=kernel_size, padding=kernel_size // 2, groups=ch, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(ch),
        )
        self.pwconv = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dwconv(x)
        x = self.pwconv(x)
        return x


class SmallConvMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        width = 96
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
    return SmallConvMixer()


loss_fn = nn.CrossEntropyLoss()