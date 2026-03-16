"""
Ghost bottleneck network for high speed.
- Inspired by GhostNet: cheap ghost feature maps via depthwise linear ops.
- Adds squeeze-excitation inside ghost blocks to recover accuracy with little latency.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


def ghost_module(inp: torch.Tensor, out_ch: int, ratio: int = 2) -> torch.Tensor:
    # Note: implemented as functional helper inside block for clarity.
    pass  # placeholder for static analysis; actual module below uses nn layers


class GhostModule(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, activation: nn.Module) -> None:
        super().__init__()
        init_ch = (out_ch + 1) // 2
        new_ch = out_ch - init_ch
        self.primary = nn.Sequential(
            nn.Conv2d(in_ch, init_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(init_ch),
            activation,
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(init_ch, new_ch, kernel_size=3, stride=1, padding=1, groups=init_ch, bias=False),
            nn.BatchNorm2d(new_ch),
            activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary(x)
        cheap = self.cheap(primary)
        return torch.cat([primary, cheap], dim=1)


class GhostBottleneck(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, se: bool) -> None:
        super().__init__()
        hidden_ch = max(in_ch, out_ch)
        act = nn.ReLU(inplace=True)

        self.conv1 = GhostModule(in_ch, hidden_ch, act)
        self.dw = nn.Identity()
        if stride > 1:
            self.dw = nn.Sequential(
                nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=stride, padding=1, groups=hidden_ch, bias=False),
                nn.BatchNorm2d(hidden_ch),
            )
        self.se = SEModule(hidden_ch) if se else nn.Identity()
        self.conv2 = GhostModule(hidden_ch, out_ch, act)

        self.shortcut = nn.Identity()
        if stride > 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.dw(out)
        out = self.se(out)
        out = self.conv2(out)
        return out + self.shortcut(x)


class SmallGhostNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c0 = 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            GhostBottleneck(c0, 24, stride=1, se=False),
            GhostBottleneck(24, 40, stride=2, se=True),
            GhostBottleneck(40, 64, stride=2, se=True),
            GhostBottleneck(64, 96, stride=2, se=False),
            GhostBottleneck(96, 96, stride=1, se=True),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallGhostNet()


loss_fn = nn.CrossEntropyLoss()