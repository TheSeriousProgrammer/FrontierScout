"""
Architecture: CNN with BatchNorm for CIFAR-100

Inspiration: The parent model lacks normalization which is critical for 
training stability and faster convergence. BatchNorm is a standard technique
that adds minimal inference overhead while significantly improving training.

Changes from parent:
- Added BatchNorm2d after each convolutional layer
- This should help with gradient flow and allow the network to train better
- Minimal impact on inference time
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifierBN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifierBN()


loss_fn = nn.CrossEntropyLoss()