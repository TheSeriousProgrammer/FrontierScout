"""Current architecture: Moderately widens train_000014's Swish residuals, adds tuned 0.05 dropout post-SiLU for balance (gen3 hypo from Swish+residuals).
Inspirations: Residuals for flow (He et al., 2016), BN for norm, SiLU for activation, dropout for lightweight reg (Srivastava et al., 2014).
Changes: Tune dropout to 0.05 after relu2/relu3, targeting stabilized acc >0.21 at ms <0.13 vs parent 0.2132/0.1309."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(48, 77, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(77)
        self.relu2 = nn.SiLU()
        self.drop2 = nn.Dropout2d(0.05)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(77, 224, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(224)
        self.relu3 = nn.SiLU()
        self.drop3 = nn.Dropout2d(0.05)
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(224, 100)
        self.shortcut1 = nn.Conv2d(48, 77, kernel_size=1, stride=2)  # Stride 2 to downsample spatial dimensions to match after pool2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.drop2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool2(x)
        x = x + self.shortcut1(residual)
        x = self.pool3(self.drop3(self.relu3(self.bn3(self.conv3(x)))))
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()