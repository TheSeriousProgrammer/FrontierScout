"""
GhostMBConv-SE: ghost bottlenecks with SE to reclaim accuracy at low compute.
- Uses GhostNet-style feature split for cheap expansions, depthwise for spatial mixing,
  and SE on all blocks; moderate widths to balance speed and accuracy.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_divisible(v: int, divisor: int = 4) -> int:
    return int((v + divisor - 1) // divisor) * divisor


class GhostModule(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, ratio: int = 2, act: nn.Module | None = nn.SiLU()) -> None:
        super().__init__()
        init_channels = int(out_ch / ratio)
        new_channels = out_ch - init_channels
        self.primary = nn.Sequential(
            nn.Conv2d(in_ch, init_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(init_channels),
            act if act is not None else nn.Identity(),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, kernel_size=3, stride=1, padding=1, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            act if act is not None else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary(x)
        x2 = self.cheap(x1)
        return torch.cat([x1, x2], dim=1)


class GhostBottleneck(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, use_se: bool = True, hidden_ch: int | None = None) -> None:
        super().__init__()
        hidden = hidden_ch or _make_divisible(out_ch, 4)
        self.stride = stride
        self.use_res = (stride == 1 and in_ch == out_ch)

        self.ghost1 = GhostModule(in_ch, hidden, act=nn.SiLU())
        self.dw = nn.Identity()
        if stride > 1:
            self.dw = nn.Sequential(
                nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden),
            )
        self.se = nn.Identity()
        if use_se:
            squeezed = max(8, hidden // 4)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(hidden, squeezed, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(squeezed, hidden, kernel_size=1),
                nn.Sigmoid(),
            )
        self.ghost2 = GhostModule(hidden, out_ch, act=None)
        self.shortcut = nn.Identity()
        if not self.use_res:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ghost1(x)
        out = self.dw(out)
        out = out * self.se(out)
        out = self.ghost2(out)
        if self.use_res:
            out = out + x
        else:
            out = out + self.shortcut(x)
        return out


class SmallGhostNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            GhostBottleneck(16, 24, stride=1, use_se=True, hidden_ch=24),
            GhostBottleneck(24, 32, stride=2, use_se=True, hidden_ch=32),
            GhostBottleneck(32, 48, stride=2, use_se=True, hidden_ch=48),
            GhostBottleneck(48, 80, stride=2, use_se=True, hidden_ch=80),
            GhostBottleneck(80, 80, stride=1, use_se=True, hidden_ch=96),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(80, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallGhostNet()


loss_fn = nn.CrossEntropyLoss()