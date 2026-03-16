"""
Current architecture: Extends train_000007's residual BN with MBConv-inspired blocks (Tan & Le, 2019) for efficient scaling.
Inspirations: Inverted residual (Sandler et al., 2018), depthwise sep (Howard et al., 2017), BN integrations, gen1 MBConv hypo on Swish.
Changes: Replace conv2+skip with MBConv (expand1x to 128, depthwise, pointwise out), keep SiLU, aiming acc>0.205 at ms<0.08 via param ops balance.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # First block
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        # MBConv block for middle
        self.expand = nn.Conv2d(32, 128, kernel_size=1)  # Expand
        self.bn_expand = nn.BatchNorm2d(128)
        self.depthwise = nn.Conv2d(128, 128, kernel_size=3, groups=128, padding=1)
        self.bn_dw = nn.BatchNorm2d(128)
        self.pointwise = nn.Conv2d(128, 160, kernel_size=1)  # Out
        self.bn_pw = nn.BatchNorm2d(160)
        self.shortcut = nn.Conv2d(32, 160, kernel_size=1, stride=2)  # Downsample shortcut
        # Third conv
        self.conv3 = nn.Conv2d(160, 160, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(160)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.relu(self.bn_expand(self.expand(x)))
        x = self.relu(self.bn_dw(self.depthwise(x)))
        x = self.bn_pw(self.pointwise(x))
        x = nn.functional.max_pool2d(x, 2)
        x = x + self.shortcut(residual)
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()