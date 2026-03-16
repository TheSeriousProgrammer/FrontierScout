"""
FastWide Tail: lean stem, aggressive widening mid/late with two stride-1 top blocks (5x5 then 3x3) using SE MBConvs.
- Keeps compute low upfront (16-channel stem) but ramps width to recover accuracy.
- Mixed depthwise kernels (5x5 mid/top) and double top blocks aim to approach best accuracies while staying fast.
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
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch

        layers = []
        if expand != 1:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
            ])
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            SEModule(mid_ch),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallMBNetFastWide(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c0 = 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(),
        )
        self.stages = nn.Sequential(
            MBConv(c0, 24, stride=1, expand=3, k=3),
            MBConv(24, 40, stride=2, expand=3, k=5),
            MBConv(40, 72, stride=2, expand=3, k=5),
            MBConv(72, 112, stride=2, expand=4, k=3),
            MBConv(112, 128, stride=1, expand=4, k=5),
            MBConv(128, 128, stride=1, expand=4, k=3),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNetFastWide()


loss_fn = nn.CrossEntropyLoss()