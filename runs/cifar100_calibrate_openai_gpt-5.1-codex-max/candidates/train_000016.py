"""
MBConv-SE Plus: two-stage stem, mid-stage extra stride-1 block, and widened tail.
- Builds on MBConv+SE with SiLU; adds a second stem conv for richer early features.
- Introduces an extra stride-1 MBConv at mid width and widens the final stage (->112)
  to lift accuracy with minimal latency increase; uses selective 5x5 depthwise late.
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
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4) -> None:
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
            nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            SEModule(mid_ch, reduction=se_red),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallMBNetPlus(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Two-layer stem for better early features without heavy cost
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.stages = nn.Sequential(
            MBConv(24, 32, stride=1, expand=3, k=3, se_red=6),
            MBConv(32, 48, stride=2, expand=3, k=5, se_red=6),
            MBConv(48, 72, stride=2, expand=3, k=3, se_red=4),
            MBConv(72, 72, stride=1, expand=4, k=3, se_red=4),   # extra mid-depth refinement
            MBConv(72, 112, stride=2, expand=4, k=3, se_red=4),
            MBConv(112, 112, stride=1, expand=4, k=5, se_red=4),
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
    return SmallMBNetPlus()


loss_fn = nn.CrossEntropyLoss()