"""
Residual DS-Conv + SE: MobileNetV1-style depthwise separables with residuals and h-swish.
- Adds lightweight SE after pointwise convs and residual skips on stride-1 blocks for accuracy.
- Keeps widths modest to maintain very low latency while improving feature reuse.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DSResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.use_res = (stride == 1 and in_ch == out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.Hardswish(),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Hardswish(),
            nn.AdaptiveAvgPool2d(1),
        )
        squeezed = max(8, out_ch // 4)
        self.se = nn.Sequential(
            nn.Conv2d(out_ch, squeezed, kernel_size=1),
            nn.Hardswish(),
            nn.Conv2d(squeezed, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block[:-1](x)  # everything except last AdaptiveAvgPool2d
        pooled = self.block[-1](out)
        scale = self.se(pooled)
        out = out * scale
        if self.use_res:
            out = out + x
        return out


class SmallDSResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(),
        )
        self.features = nn.Sequential(
            DSResBlock(16, 32, stride=2),
            DSResBlock(32, 48, stride=2),
            DSResBlock(48, 72, stride=2),
            DSResBlock(72, 72, stride=1),
            DSResBlock(72, 96, stride=1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallDSResNet()


loss_fn = nn.CrossEntropyLoss()