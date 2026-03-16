"""
MobileNetV2-inspired inverted bottleneck architecture with depthwise separable convolutions.

This architecture incorporates:
- Inverted residual blocks with expansion-depthwise-projection structure (MobileNetV2)
- Depthwise separable convolutions for computational efficiency
- Residual connections for better gradient flow
- Linear bottlenecks to preserve information in low-dimensional space

Changes from parent:
- Added inverted bottleneck structure with expansion factor 4
- Implemented depthwise separable convolutions (reduces parameters by ~8-9x)
- Added skip connections in bottleneck blocks
- Increased network depth with 3 bottleneck stages (32->64->128 channels)
- Added batch normalization for training stability
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InvertedBottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, expand_ratio: int = 4) -> None:
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels
        
        layers = []
        # Expansion phase
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        
        # Depthwise phase
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        
        # Projection phase (linear)
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class InvertedBottleneckClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Initial conv - larger for better feature extraction
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # Inverted bottleneck stages
        self.stage1 = InvertedBottleneck(32, 32, stride=1, expand_ratio=4)
        self.stage2 = InvertedBottleneck(32, 64, stride=2, expand_ratio=4)
        self.stage3 = InvertedBottleneck(64, 64, stride=1, expand_ratio=4)
        self.stage4 = InvertedBottleneck(64, 128, stride=2, expand_ratio=4)
        self.stage5 = InvertedBottleneck(128, 128, stride=1, expand_ratio=4)
        
        # Final layers
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        return self.head(x)


def build_model() -> nn.Module:
    return InvertedBottleneckClassifier()


loss_fn = nn.CrossEntropyLoss()