"""
Progressive channel growth with staged attention mechanism.

This architecture incorporates:
- Progressive width scaling (32->48->96->192)
- SE attention in middle and late stages
- Depthwise separable convolutions
- Residual connections for all stages
- Inverted bottleneck structure with moderate expansion

Inspirations:
- EfficientNet progressive scaling
- MobileNetV4 staged attention
- ResNet bottleneck design

Changes from parent (train_000005):
- Increased depth to 8 blocks for better capacity
- Progressive channel growth (32->48->96->192)
- SE attention in stages 4-8 (middle and late)
- Expansion ratio of 3x for efficiency
- Added group normalization option consideration
- Better balance between depth and width
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid_ch = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_ch, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_ch, channels, bias=False),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ProgressiveBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, 
                 expand_ratio: float = 3.0, use_se: bool = False) -> None:
        super().__init__()
        hidden_dim = int(in_ch * expand_ratio)
        self.use_residual = stride == 1 and in_ch == out_ch
        
        layers = []
        
        # Expansion
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        
        # Depthwise
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        
        # SE
        if use_se:
            layers.append(SqueezeExcitation(hidden_dim))
        
        # Projection
        layers.extend([
            nn.Conv2d(hidden_dim, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        
        self.block = nn.Sequential(*layers)
        
        if not self.use_residual and (stride != 1 or in_ch != out_ch):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return out + x
        elif self.shortcut is not None:
            return out + self.shortcut(x)
        return out


class ProgressiveNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # Stage 1-2: 32->48 channels, no SE
        self.stage1 = ProgressiveBlock(32, 48, stride=1, expand_ratio=3.0, use_se=False)
        self.stage2 = ProgressiveBlock(48, 48, stride=1, expand_ratio=3.0, use_se=False)
        
        # Stage 3-4: 48->96 channels, SE in stage 4
        self.stage3 = ProgressiveBlock(48, 96, stride=2, expand_ratio=3.0, use_se=False)
        self.stage4 = ProgressiveBlock(96, 96, stride=1, expand_ratio=3.0, use_se=True)
        
        # Stage 5-8: 96->192 channels, SE enabled
        self.stage5 = ProgressiveBlock(96, 192, stride=2, expand_ratio=3.0, use_se=True)
        self.stage6 = ProgressiveBlock(192, 192, stride=1, expand_ratio=3.0, use_se=True)
        self.stage7 = ProgressiveBlock(192, 192, stride=1, expand_ratio=3.0, use_se=True)
        self.stage8 = ProgressiveBlock(192, 192, stride=1, expand_ratio=3.0, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(192, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        x = self.stage8(x)
        return self.head(x)


def build_model() -> nn.Module:
    return ProgressiveNet()


loss_fn = nn.CrossEntropyLoss()