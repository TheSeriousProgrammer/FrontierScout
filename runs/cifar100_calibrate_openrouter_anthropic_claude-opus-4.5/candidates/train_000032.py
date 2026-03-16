"""
Architecture: 5-block CNN with lightweight residual connections

Inspiration: train_000030 (30.25%, 0.055ms) proved 5-block is optimal depth.
train_000028 (27.29%, 0.049ms) showed residuals help gradient flow.
This combines both insights.

Changes from train_000030:
- Added residual connections at 4x4 and 2x2 spatial resolutions
- 1x1 projections for channel matching (cheap at small spatial sizes)
- Same channel pattern: 24→48→96→144→192
- Keep pool at every block for spatial reduction

Hypothesis: Residual connections at later blocks (small spatial) help gradient
flow during training with minimal inference overhead. Combined with train_000030's
winning architecture, this should push accuracy above 30%.
Target: >31% accuracy under 0.060ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Residual5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Early blocks: standard sequential (large spatial, expensive residuals)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        # Block 4 with residual at 4x4: 96 -> 144
        self.conv4 = nn.Conv2d(96, 144, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(144)
        self.skip4 = nn.Conv2d(96, 144, kernel_size=1)
        self.pool4 = nn.MaxPool2d(2)
        
        # Block 5 with residual at 2x2: 144 -> 192
        self.conv5 = nn.Conv2d(144, 192, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(192)
        self.skip5 = nn.Conv2d(144, 192, kernel_size=1)
        
        self.final = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standard early blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Residual block 4 (4x4 spatial)
        identity = self.skip4(x)
        x = self.relu(self.bn4(self.conv4(x)) + identity)
        x = self.pool4(x)
        
        # Residual block 5 (2x2 spatial)
        identity = self.skip5(x)
        x = self.relu(self.bn5(self.conv5(x)) + identity)
        
        # Final pooling and classifier
        x = self.final(x)
        return x


def build_model() -> nn.Module:
    return Residual5BlockCNN()


loss_fn = nn.CrossEntropyLoss()