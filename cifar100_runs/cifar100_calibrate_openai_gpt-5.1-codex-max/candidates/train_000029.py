"""
ECA-MBConv: swaps SE for lightweight ECA attention in the proven MBConv layout (two-layer stem, mixed kernels).
- ECA preserves channel attention with fewer parameters/ops, aiming to reduce latency while retaining accuracy.
- Widths follow the strong parent (train_000006) pattern for efficiency.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ECALayer(nn.Module):
    def __init__(self, ch: int, k_size: int = 3) -> None:
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.act(y).transpose(-1, -2).unsqueeze(-1)
        return x * y


class MBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, eca_k: int = 3) -> None:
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
            ECALayer(mid_ch, k_size=eca_k),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallMBNetECA(nn.Module):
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
            MBConv(stem_width, 32, stride=1, expand=3, k=3, eca_k=3),
            MBConv(32, 48, stride=2, expand=3, k=5, eca_k=3),
            MBConv(48, 72, stride=2, expand=3, k=5, eca_k=3),
            MBConv(72, 112, stride=2, expand=4, k=3, eca_k=5),
            MBConv(112, 112, stride=1, expand=4, k=3, eca_k=5),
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
    return SmallMBNetECA()


loss_fn = nn.CrossEntropyLoss()