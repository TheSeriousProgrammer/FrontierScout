"""
Current architecture: Fuses separable depthwise/pointwise from train_000021 with residuals, adding BN/SiLU stabilization.
Inspirations: MobileNetV2 bottles (Howard et al., 2018) for efficiency, ResNet flow (He et al., 2016), EfficientNet separables (Tan & Le, 2019).
Changes: Add skip conv for residual from conv1 to conv2 output, BN after each block, SiLU throughout, targeting acc >0.185 (up from parent 0.1791) at ms <0.075 via hybrid capacity/efficiency.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2d = nn.Conv2d(32, 32, kernel_size=3, groups=32, padding=1)  # Depthwise
        self.bn2d = nn.BatchNorm2d(32)
        self.conv2p = nn.Conv2d(32, 64, kernel_size=1)  # Pointwise
        self.bn2p = nn.BatchNorm2d(64)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv3d = nn.Conv2d(64, 64, kernel_size=3, groups=64, padding=1)  # Depthwise equiv
        self.bn3d = nn.BatchNorm2d(64)
        self.conv3p = nn.Conv2d(64, 160, kernel_size=1)  # Pointwise
        self.bn3p = nn.BatchNorm2d(160)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(160, 100)
        self.shortcut = nn.Conv2d(32, 64, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2p(self.conv2p(self.bn2d(self.conv2d(x))))))
        x = x + self.shortcut(residual)
        x = self.pool3(self.relu3(self.bn3p(self.conv3p(self.bn3d(self.conv3d(x))))))
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()