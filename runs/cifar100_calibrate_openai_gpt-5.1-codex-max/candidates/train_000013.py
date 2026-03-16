"""
MixDepthwise MBConv: inverted bottlenecks with split 3x3/5x5 depthwise branches plus SE.
- Inspired by EfficientNet MBConv (parents 000003/000006) but replaces single DW conv with
  a lightweight mix of kernels to enrich receptive fields without large cost.
- Keeps SiLU + SE; widths similar to 000006 to balance accuracy/latency.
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


class MixDW(nn.Module):
    def __init__(self, ch: int, stride: int = 1) -> None:
        super().__init__()
        c1 = ch // 2
        c2 = ch - c1
        self.dw3 = nn.Conv2d(c1, c1, kernel_size=3, stride=stride, padding=1, groups=c1, bias=False)
        self.dw5 = nn.Conv2d(c2, c2, kernel_size=5, stride=stride, padding=2, groups=c2, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [x.shape[1] // 2, x.shape[1] - x.shape[1] // 2], dim=1)
        y1 = self.dw3(x1)
        y2 = self.dw5(x2)
        y = torch.cat([y1, y2], dim=1)
        y = self.bn(y)
        y = self.act(y)
        return y


class MBConvMix(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
            ]
        layers += [
            MixDW(mid_ch, stride=stride),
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


class SmallMBNetMix(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        stem_width = 24
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.SiLU(),
            nn.Conv2d(stem_width, stem_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_width),
            nn.SiLU(),
        )
        self.stages = nn.Sequential(
            MBConvMix(stem_width, 32, stride=1, expand=3),
            MBConvMix(32, 48, stride=2, expand=3),
            MBConvMix(48, 72, stride=2, expand=3),
            MBConvMix(72, 112, stride=2, expand=4),
            MBConvMix(112, 112, stride=1, expand=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(112, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNetMix()


loss_fn = nn.CrossEntropyLoss()