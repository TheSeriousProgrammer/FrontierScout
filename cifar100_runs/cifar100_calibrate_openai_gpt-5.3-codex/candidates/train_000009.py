"""
Normalization-free residual CNN for CPU-friendly dense convolutions.

Inspiration:
- ResNet-style identity shortcuts for easier optimization.
- Parent seed's fast no-BN execution characteristics.

Changes vs parents:
- Adds simple residual learning without BatchNorm.
- Uses stride-2 transitions between stages for compute efficiency.
- Keeps dense 3x3 conv kernels (avoids depthwise operator overhead concerns).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlockNoBN(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.act(y)
        y = self.conv2(y)
        return self.act(x + y)


class ResidualNoBNCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.stage1 = ResidualBlockNoBN(32)

        self.down2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.stage2 = ResidualBlockNoBN(64)

        self.down3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.stage3 = ResidualBlockNoBN(128)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down2(x)
        x = self.stage2(x)
        x = self.down3(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ResidualNoBNCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.04)