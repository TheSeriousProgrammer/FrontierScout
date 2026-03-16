"""
ShuffleNetV2-style backbone with selective SE.
- Follows ShuffleNetV2 split-merge efficiency; inserts SE in the stride-2 downsample branch
  to preserve information with little overhead.
- Kept channel sizes moderate to retain speed while aiming for better accuracy than prior Shuffle variant.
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


def channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    b, c, h, w = x.size()
    assert c % groups == 0
    x = x.view(b, groups, c // groups, h, w)
    x = x.permute(0, 2, 1, 3, 4).contiguous()
    return x.view(b, c, h, w)


class ShuffleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int) -> None:
        super().__init__()
        branch_ch = out_ch // 2
        if stride == 1:
            self.branch1 = None
            self.branch2 = nn.Sequential(
                nn.Conv2d(branch_ch, branch_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_ch, branch_ch, 3, stride, 1, groups=branch_ch, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.Conv2d(branch_ch, branch_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, branch_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
                SEModule(branch_ch),
            )
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_ch, branch_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_ch, branch_ch, 3, stride, 1, groups=branch_ch, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.Conv2d(branch_ch, branch_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.branch1 is None:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        out = channel_shuffle(out, 2)
        return out


class SmallShuffleSE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            ShuffleBlock(24, 48, stride=2),
            ShuffleBlock(48, 48, stride=1),
        )
        self.stage3 = nn.Sequential(
            ShuffleBlock(48, 96, stride=2),
            ShuffleBlock(96, 96, stride=1),
        )
        self.stage4 = nn.Sequential(
            ShuffleBlock(96, 160, stride=2),
            ShuffleBlock(160, 160, stride=1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallShuffleSE()


loss_fn = nn.CrossEntropyLoss()