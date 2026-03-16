"""
Inspired by ResNet architectures (He et al., 2016), which use residual blocks to allow deep networks by adding skip connections,
reducing vanishing gradient issues. Base changes from parent: Added one residual block after the second conv layer, using a
simple 1x1 conv to match channels, aiming for >0.12 accuracy with <0.06ms inference by enabling depth.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),  # Residual conv
            nn.ReLU(),
        )
        self.skip = nn.Conv2d(32, 64, kernel_size=1)  # Skip connection to match channels
        self.pool = nn.MaxPool2d(2)
        self.final = nn.Sequential(
            nn.Conv2d(64, 160, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.net(x)  # Up to second relu
        x1 = x1 + self.net[0](self.pool(x)) + self.skip(x)  # Residual: output + direct + skip
        x1.requires_grad_(True)
        x = self.final(x1)
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()