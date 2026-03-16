"""
ConvMixer-MB Hybrid: compact ConvMixer-style token mixing upfront, then MBConv tail with SE.
- Early ConvMixer blocks (depthwise + pointwise with residual) enlarge receptive field efficiently.
- MBConv tail restores inverted residual benefits and SE attention for accuracy; kept shallow to stay fast.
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


class ConvMixerBlock(nn.Module):
    def __init__(self, ch: int, k: int = 5) -> None:
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=k, padding=k // 2, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x) + x
        y = self.pw(y)
        return y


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


class SmallConvMixerMB(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        ch = 48
        self.stem = nn.Sequential(
            nn.Conv2d(3, ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(),
        )
        self.mixer = nn.Sequential(
            ConvMixerBlock(ch, k=5),
            ConvMixerBlock(ch, k=5),
        )
        self.tail = nn.Sequential(
            MBConv(ch, 72, stride=2, expand=4, k=5),
            MBConv(72, 104, stride=2, expand=4, k=3),
            MBConv(104, 128, stride=1, expand=4, k=3),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.mixer(x)
        x = self.tail(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallConvMixerMB()


loss_fn = nn.CrossEntropyLoss()