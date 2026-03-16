"""
MBConv-XL Tail: two-layer stem + SE MBConvs, widened tail to 128 with an extra stride-1 block.
- Inspired by the best MBConv+SE parents (train_000003, train_000006): two-stage stem for better low-level capture.
- Uses mixed kernels (3x3 early, 5x5 mid) and expansion=4 for stable capacity; widens final stage to 128 and adds a second top block to push accuracy while keeping latency modest.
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
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallMBNetXL(nn.Module):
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
            MBConv(stem_width, 32, stride=1, expand=4, k=3),
            MBConv(32, 48, stride=2, expand=4, k=5),
            MBConv(48, 64, stride=2, expand=4, k=5),
            MBConv(64, 96, stride=2, expand=4, k=3),
            MBConv(96, 128, stride=1, expand=4, k=5),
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
    return SmallMBNetXL()


loss_fn = nn.CrossEntropyLoss()