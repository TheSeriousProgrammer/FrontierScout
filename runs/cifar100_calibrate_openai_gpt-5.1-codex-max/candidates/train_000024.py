"""
MobileNetV3-ish Lite: H-Swish throughout, SE on all stride-2/wide blocks, and early fused blocks.
Keeps widths modest and depth compact to retain speed while seeking better accuracy than Ghost-style baselines.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModuleHS(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.Hardswish(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class FusedMBConvHS(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.Hardswish(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class MBConvHS(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se: bool = True, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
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
            SEModuleHS(mid_ch, reduction=se_red) if se else nn.Identity(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallMV3Lite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(),
        )
        self.blocks = nn.Sequential(
            FusedMBConvHS(16, 16, stride=1, expand=2),
            FusedMBConvHS(16, 24, stride=2, expand=2),
            MBConvHS(24, 40, stride=2, expand=3, k=5, se=True, se_red=4),
            MBConvHS(40, 80, stride=2, expand=3, k=5, se=True, se_red=4),
            MBConvHS(80, 96, stride=1, expand=4, k=5, se=True, se_red=4),
            MBConvHS(96, 112, stride=1, expand=4, k=3, se=True, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(112, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMV3Lite()


loss_fn = nn.CrossEntropyLoss()