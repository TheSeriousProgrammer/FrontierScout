"""
ShuffleNetV2-inspired lightweight CNN.
- Uses channel split, depthwise conv, and channel shuffle to maintain efficiency.
- Stride-2 units reduce spatial size with minimal compute.
- Small channel widths keep latency low; global pooling for classification head.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    b, c, h, w = x.shape
    assert c % groups == 0, "Channels not divisible by groups"
    x = x.view(b, groups, c // groups, h, w)
    x = x.permute(0, 2, 1, 3, 4).contiguous()
    return x.view(b, c, h, w)


class ShuffleUnit(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        mid_ch = out_ch // 2

        if stride == 1:
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_ch // 2, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            )
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out2 = self.branch2(x2)
            out = torch.cat((x1, out2), dim=1)
        else:
            out1 = self.branch1(x)
            out2 = self.branch2(x)
            out = torch.cat((out1, out2), dim=1)
        out = channel_shuffle(out, groups=2)
        return out


class SmallShuffleNetV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )

        self.stage2 = self._make_stage(24, 48, repeat=2, stride=2)
        self.stage3 = self._make_stage(48, 96, repeat=2, stride=2)
        self.stage4 = self._make_stage(96, 192, repeat=2, stride=2)

        self.conv_last = nn.Sequential(
            nn.Conv2d(192, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(192, 100)

    def _make_stage(self, in_ch: int, out_ch: int, repeat: int, stride: int) -> nn.Sequential:
        layers = [ShuffleUnit(in_ch, out_ch, stride=stride)]
        for _ in range(repeat - 1):
            layers.append(ShuffleUnit(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv_last(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def build_model() -> nn.Module:
    return SmallShuffleNetV2()


loss_fn = nn.CrossEntropyLoss()