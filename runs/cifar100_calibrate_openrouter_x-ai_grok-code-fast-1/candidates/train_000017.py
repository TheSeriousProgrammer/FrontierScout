"""
Current architecture: Moderately widens train_000014's channels with reduced scaling for efficiency, retaining SiLU and residuals.
Inspirations: MobileNetV2 channel scaling (Howard et al., 2018) for balanced capacity, ResNet skips (He et al., 2016), SiLU activations (gen1/2 evals).
Changes: Slight width bump (32->42,64->85,160->208) avoiding steep ms hikes (parent 0.2132 acc/0.1309 ms), aiming acc >0.22 at ms <0.11 via optimal scaling.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 42, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(42)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(42, 85, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(85)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(85, 208, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(208)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(208, 100)
        self.shortcut1 = nn.Conv2d(42, 85, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x + self.shortcut1(residual)
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()