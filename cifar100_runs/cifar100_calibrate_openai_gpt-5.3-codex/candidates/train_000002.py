"""
Depthwise-separable residual CNN for stronger accuracy at modest cost.

Inspiration:
- MobileNet/efficient CNN depthwise separable operators.
- ResNet-style skip connections for optimization stability.

Changes vs parent:
- Replaces standard heavy conv stack with DS residual blocks.
- Adds normalization and residual learning to improve representation quality.
- Retains global average pooling + linear head for compact inference path.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DSResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.act = nn.ReLU(inplace=True)

        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out + self.skip(x)
        return self.act(out)


class DSResNetTiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = nn.Sequential(
            DSResBlock(32, 48, stride=1),
            DSResBlock(48, 48, stride=1),
        )
        self.stage2 = nn.Sequential(
            DSResBlock(48, 96, stride=2),
            DSResBlock(96, 96, stride=1),
        )
        self.stage3 = nn.Sequential(
            DSResBlock(96, 160, stride=2),
            DSResBlock(160, 160, stride=1),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return DSResNetTiny()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)