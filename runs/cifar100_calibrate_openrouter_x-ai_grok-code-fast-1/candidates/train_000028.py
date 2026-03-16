"""
Current architecture: Adds tuned dropout (0.05) post-activation on train_000014's wider residual SiLU base for stabilization.
Inspirations: Residual nets (He et al., 2016), SiLU swish (Howard et al., 2018), dropout regularization (Srivastava et al., 2014) tuned for small datasets.
Changes: Insert 0.05 dropout after SiLU layers, aiming acc >0.218 (boosting parent 0.2132) at ms <0.135 via overfitting control without heavy overhead.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.SiLU()
        self.drop1 = nn.Dropout(0.05)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(48, 77, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(77)
        self.relu2 = nn.SiLU()
        self.drop2 = nn.Dropout(0.05)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(77, 224, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(224)
        self.relu3 = nn.SiLU()
        self.drop3 = nn.Dropout(0.05)
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(224, 100)
        self.shortcut1 = nn.Conv2d(48, 77, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.drop1(self.relu(self.bn1(self.conv1(x)))))
        residual = x
        x = self.pool2(self.drop2(self.relu2(self.bn2(self.conv2(x)))))
        x = x + self.shortcut1(residual)
        x = self.pool3(self.drop3(self.relu3(self.bn3(self.conv3(x)))))
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()