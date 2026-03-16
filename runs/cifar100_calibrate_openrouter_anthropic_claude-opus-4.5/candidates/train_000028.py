"""
Architecture: 6-block CNN with lightweight residual connections at small spatial sizes

Inspiration: train_000021 (26.96%, 0.050ms) is the current accuracy champion.
ResNets generally train better due to gradient flow, but full ResNet style
was too slow (Gen 0). This adds minimal residuals only where they're cheap.

Changes from train_000021:
- Added residual connections at 4x4 spatial resolution (blocks 4-5)
- Only add skip where input/output channels match to avoid projection cost
- Keep the successful 24→48→96→128→160→192 channel pattern
- Use matching channels at block 4 input and block 5 output for skip

Hypothesis: Skip connections help gradient flow in deeper networks. By only
adding them at small spatial resolutions where compute is cheap, we get the
training benefit without significant inference cost.
Target: >27% accuracy under 0.055ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LightResidual6BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Early blocks: standard sequential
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
        
        # Residual section at 4x4: blocks 4 and 5 with skip
        # Block 4: 96 -> 128
        self.conv4 = nn.Conv2d(96, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.skip4 = nn.Conv2d(96, 128, kernel_size=1)  # 1x1 projection (small at 4x4)
        
        # Block 5: 128 -> 160 with pool
        self.conv5 = nn.Conv2d(128, 160, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(160)
        self.pool5 = nn.MaxPool2d(2)
        
        # Block 6: final at 2x2
        self.block6 = nn.Sequential(
            nn.Conv2d(160, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        
        self.fc = nn.Linear(192, 100)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standard blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Residual block 4 (4x4 spatial)
        identity = self.skip4(x)
        x = self.relu(self.bn4(self.conv4(x)) + identity)
        
        # Block 5 with pooling (no residual due to spatial change)
        x = self.relu(self.bn5(self.conv5(x)))
        x = self.pool5(x)
        
        # Final block
        x = self.block6(x)
        x = self.fc(x)
        return x


def build_model() -> nn.Module:
    return LightResidual6BlockCNN()


loss_fn = nn.CrossEntropyLoss()