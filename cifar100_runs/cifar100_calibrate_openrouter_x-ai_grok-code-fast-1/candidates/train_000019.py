"""
Current architecture: Enhances spatial pooling on train_000011's Swish+residuals by inserting a 1x1 conv for feature squeeze.
Inspirations: EfficientNet's dimension squeeze-excite proxies (Tan & Le, 2019), ResNet residuals (He et al., 2016), SiLU activations.
Changes: Add 1x1 conv (160->160) before adaptive pool to refine features, bypassing depth add (parent 0.2068 acc/0.0742 ms), aspiring acc >0.215 at ms <0.08 via matched flow.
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
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 160, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(160)
        self.relu3 = nn.SiLU()
        self.squeeze_conv = nn.Conv2d(160, 160, kernel_size=1)
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(160, 100)
        self.shortcut1 = nn.Conv2d(32, 64, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x + self.shortcut1(residual)
        x = self.squeeze_conv(self.relu3(self.bn3(self.conv3(x))))
        x = self.pool3(x)
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()