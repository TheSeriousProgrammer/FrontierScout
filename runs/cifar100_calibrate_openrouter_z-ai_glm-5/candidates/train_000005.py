"""
Balanced efficient architecture with wider initial layers and squeeze-excitation.

This architecture incorporates:
- Wider initial layers for better feature extraction (MobileNetV4 philosophy)
- Depthwise separable convolutions for efficiency
- Squeeze-excitation attention for feature recalibration
- Progressive channel growth with balanced stages
- Moderate depth increase to combat underfitting

Changes from parent:
- Increased initial channel width from 32 to 48 for better capacity
- Added SE attention in final stage for feature selection
- Implemented depthwise separable convs throughout
- Added 4 stages with residual-style connections
- Balanced design to improve accuracy while keeping inference fast
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid_channels = max(channels // reduction, 8)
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


class EfficientBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, use_se: bool = False) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.se = SqueezeExcitation(out_channels) if use_se else None
        
        if not self.use_residual and (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.depthwise(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.pointwise(out)
        out = self.bn2(out)
        
        if self.se is not None:
            out = self.se(out)
        
        if self.use_residual:
            out = out + identity
        elif self.shortcut is not None:
            out = out + self.shortcut(identity)
        
        out = self.relu(out)
        return out


class BalancedEfficientNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Wider stem for better initial feature extraction
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        
        # Progressive stages
        self.stage1 = EfficientBlock(48, 64, stride=1, use_se=False)
        self.stage2 = EfficientBlock(64, 64, stride=1, use_se=False)
        self.stage3 = EfficientBlock(64, 128, stride=2, use_se=False)
        self.stage4 = EfficientBlock(128, 128, stride=1, use_se=False)
        self.stage5 = EfficientBlock(128, 256, stride=2, use_se=True)
        self.stage6 = EfficientBlock(256, 256, stride=1, use_se=True)
        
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
    return BalancedEfficientNet()


loss_fn = nn.CrossEntropyLoss()