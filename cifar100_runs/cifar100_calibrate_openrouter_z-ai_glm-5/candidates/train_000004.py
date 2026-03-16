"""
Universal Inverted Bottleneck (UIB) architecture inspired by MobileNetV4.

This architecture incorporates:
- Universal Inverted Bottleneck blocks (MobileNetV4)
- Flexible depthwise convolution placement
- Optional extra depthwise for extended receptive field
- Efficient expansion-projection structure

Changes from parent:
- Implemented UIB blocks with configurable depthwise layers
- Added extra depthwise option for larger receptive field
- Created 3-stage architecture with progressive channel growth
- Added squeeze-excitation for channel attention
- Balanced MACs and memory bandwidth for universal efficiency
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid_channels = channels // reduction
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class UIBBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, 
                 expand_ratio: float = 4.0, extra_dw: bool = False) -> None:
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_residual = stride == 1 and in_channels == out_channels
        
        layers = []
        
        # Expansion
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        
        # Extra depthwise (before main depthwise)
        if extra_dw:
            layers.extend([
                nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        
        # Main depthwise
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        
        # Squeeze-excitation
        layers.append(SqueezeExcitation(hidden_dim))
        
        # Projection
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.block(x)
        return self.block(x)


class UIBClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Stem with larger initial conv
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # UIB stages
        self.stage1 = UIBBlock(32, 64, stride=1, expand_ratio=4.0, extra_dw=False)
        self.stage2 = UIBBlock(64, 64, stride=1, expand_ratio=4.0, extra_dw=False)
        self.stage3 = UIBBlock(64, 128, stride=2, expand_ratio=4.0, extra_dw=True)
        self.stage4 = UIBBlock(128, 128, stride=1, expand_ratio=4.0, extra_dw=False)
        self.stage5 = UIBBlock(128, 256, stride=2, expand_ratio=4.0, extra_dw=True)
        self.stage6 = UIBBlock(256, 256, stride=1, expand_ratio=4.0, extra_dw=False)
        
        # Head
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        return self.head(x)


def build_model() -> nn.Module:
    return UIBClassifier()


loss_fn = nn.CrossEntropyLoss()