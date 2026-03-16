"""
Speed-lean Hybrid with 120 Head: stride-2 stem plus a fused stride-1 enrichment,
a moderate-width MBConv stack with a single 5x5 mid-stage, and a compact 120-channel
tail to maintain low latency while improving accuracy over the lightest variants.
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


class FusedMBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
            ]
        layers += [
            nn.Conv2d(
                mid_ch,
                mid_ch,
                kernel_size=k,
                stride=stride,
                padding=k // 2,
                groups=mid_ch,
                bias=False,
            ),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            SEModule(mid_ch, reduction=se_red),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SpeedHybrid120(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            FusedMBConv(24, 32, stride=1, expand=2),
            MBConv(32, 64, stride=2, expand=3, k=5, se_red=4),
            MBConv(64, 96, stride=2, expand=4, k=3, se_red=4),
            MBConv(96, 120, stride=1, expand=4, k=5, se_red=4),
            MBConv(120, 120, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(120, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SpeedHybrid120()


loss_fn = nn.CrossEntropyLoss()