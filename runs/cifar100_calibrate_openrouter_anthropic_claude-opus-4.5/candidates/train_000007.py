"""
Architecture: CNN with BatchNorm and Squeeze-and-Excitation (SE) attention

Inspiration: train_000001's success with BatchNorm. SE blocks add channel
attention with minimal computational overhead - just global pool + 2 small FC layers.

Changes from train_000001:
- Added lightweight SE blocks after each conv+BN+ReLU combination
- SE reduction ratio of 4 keeps the overhead minimal
- Hypothesis: Channel attention helps the network focus on important features
- Expected: Small inference overhead, potential accuracy improvement
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ConvBNSE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Block 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.se1 = SEBlock(32, reduction=4)
        self.pool1 = nn.MaxPool2d(2)
        
        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.se2 = SEBlock(64, reduction=4)
        self.pool2 = nn.MaxPool2d(2)
        
        # Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.se3 = SEBlock(128, reduction=4)
        self.pool3 = nn.MaxPool2d(2)
        
        # Block 4
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.se4 = SEBlock(256, reduction=4)
        
        # Classifier
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(256, 100)
        
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.se1(x)
        x = self.pool1(x)
        
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.se2(x)
        x = self.pool2(x)
        
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.se3(x)
        x = self.pool3(x)
        
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.se4(x)
        
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


def build_model() -> nn.Module:
    return ConvBNSE()


loss_fn = nn.CrossEntropyLoss()