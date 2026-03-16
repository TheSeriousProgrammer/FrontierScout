"""
Lightweight inverted bottleneck architecture with strategic SE placement.

This architecture enhances train_000012's successful design:
- 5 inverted bottleneck blocks with 3x expansion (proven efficient)
- Progressive channels: 32→64→128→160 (aggressive growth)
- SE only in final downsampling block (stage 3)
- NO extra_dw overhead (lesson from Gen 2)

Target: 25%+ accuracy at ~0.15ms.

Inspirations:
- train_000012's excellent 22.68% at 0.134ms performance
- train_000008's SE-in-final-stages pattern
- MobileNetV2's inverted bottleneck design

Changes from parent train_000012:
- Added SE in stage 3 (final downsampling) for channel recalibration
- Increased final channels (128→160) for capacity
- Removed extra_dw (was not used in parent, keeping it absent)
- Maintained 3x expansion ratio (proven optimal)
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


class IBBlock(nn.Module):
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
        
        # Squeeze-excitation (optional)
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


class LightIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # Stage 1: No downsampling, no SE
        self.stage1 = IBBlock(32, 64, stride=1, expand_ratio=3.0, use_se=False)
        
        # Stage 2: Downsample, no SE
        self.stage2 = IBBlock(64, 128, stride=2, expand_ratio=3.0, use_se=False)
        
        # Stage 3: Downsample WITH SE for channel recalibration
        self.stage3 = IBBlock(128, 160, stride=2, expand_ratio=3.0, use_se=True)
        
        # Stage 4-5: No downsampling, no SE
        self.stage4 = IBBlock(160, 160, stride=1, expand_ratio=3.0, use_se=False)
        self.stage5 = IBBlock(160, 160, stride=1, expand_ratio=3.0, use_se=False)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, 100),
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
    return LightIBNet()


loss_fn = nn.CrossEntropyLoss()