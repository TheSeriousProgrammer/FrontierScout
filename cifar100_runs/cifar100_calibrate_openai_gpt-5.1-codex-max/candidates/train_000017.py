"""
MBConv-Lite h-swish: latency-focused MBConv stack with h-swish and lean widths.
- Single stride-2 stem; keeps SE for stability but narrows channels and expansion.
- Uses h-swish to slightly reduce compute vs SiLU while retaining smoothness.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.Hardswish(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.Hardswish(),
            ]
        layers += [
            nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.Hardswish(),
            SEModule(mid_ch),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallMBNetLiteHS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        stem_ch = 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.Hardswish(),
        )
        self.stages = nn.Sequential(
            MBConv(stem_ch, 24, stride=1, expand=2, k=3),
            MBConv(24, 32, stride=2, expand=2, k=3),
            MBConv(32, 48, stride=2, expand=3, k=3),
            MBConv(48, 64, stride=2, expand=3, k=3),
            MBConv(64, 64, stride=1, expand=2, k=5),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNetLiteHS()


loss_fn = nn.CrossEntropyLoss()