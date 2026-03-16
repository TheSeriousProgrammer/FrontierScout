"""
Architecture: Depthwise Separable CNN for CIFAR-100

Inspiration: MobileNet showed that depthwise separable convolutions can
significantly reduce computation while maintaining accuracy. This architecture
uses this technique to be efficient while having more layers.

Changes from parent:
- Used depthwise separable convolutions (depthwise + pointwise)
- More layers enabled by efficient convolutions
- BatchNorm and ReLU6 (bounded activations like MobileNet)
- Designed for fast CPU inference
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                                    stride=stride, padding=1, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x


class MobileStyleNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        self.features = nn.Sequential(
            DepthwiseSeparableConv(32, 64),
            DepthwiseSeparableConv(64, 64),
            nn.MaxPool2d(2),
            
            DepthwiseSeparableConv(64, 128),
            DepthwiseSeparableConv(128, 128),
            nn.MaxPool2d(2),
            
            DepthwiseSeparableConv(128, 256),
            DepthwiseSeparableConv(256, 256),
            nn.MaxPool2d(2),
            
            DepthwiseSeparableConv(256, 512),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model() -> nn.Module:
    return MobileStyleNet()


loss_fn = nn.CrossEntropyLoss()