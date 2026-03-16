"""
Current architecture: Full depthwise separable fusion with BN and SiLU, building on train_000012's hybrid start (BN + seps).
Inspirations: Depthwise seps for efficiency (Howard et al., 2017 MobileNetV1), BN stabilization (Ioffe & Szegedy, 2015), SiLU for activations, ResNet residuals.
Changes: Implement full separable blocks with 1x1 expansions post-BN/SiLU, added residuals to recover capacity (parent 0.1697 acc/0.061 ms vs baseline 0.1918), targeting acc >0.19 at ms <0.06.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Block 1: Conv + BN + SiLU + Pool (no sep yet)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        # Block 2: Depthwise-Sep (dw conv + pw expand) + BN + SiLU + Pool + Residual
        self.dw_conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32)
        self.pw_conv2 = nn.Conv2d(32, 64, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        # Block 3: Depthwise-Sep + BN + SiLU + Pool
        self.dw_conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64)
        self.pw_conv3 = nn.Conv2d(64, 160, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(160)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(160, 100)
        self.shortcut1 = nn.Conv2d(32, 64, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.pw_conv2(self.dw_conv2(x)))))
        x = x + self.shortcut1(residual)
        x = self.pool3(self.relu3(self.bn3(self.pw_conv3(self.dw_conv3(x)))))
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()