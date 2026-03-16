"""
Lightweight hybrid architecture combining DW blocks with inverted bottleneck structure.

This architecture bridges the gap between ultra-light models and inverted bottleneck designs using:
- Inverted bottleneck (expansion-depthwise-concatenated with progressive pooling for efficient downsampling with SE only in final stage.
- Depthwise separable convs, 3x (expand_ratio=2) -> reduced from 3x for CIFAR-100
- Residual connections everywhere
- Progressive channels: 32→64→128
- SE only in final block
- Kept total depth manageable (5 blocks)

Target: ~22% accuracy at ~0.5ms inference.

Inspirations:
- train_000006's lightweight speed
- train_000008's inverted bottleneck accuracy gains
- Hypothesis H1: slightly larger channels + minimal SE improves accuracy without hurting speed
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


class LightIBBlock(nn.Module):
    """Lightweight inverted bottleneck without full expansion overhead."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = False) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        
        # Light expansion (2x instead of 3-4x)
        hidden = in_ch if in_ch == out_ch and stride == 1 else max(in_ch, out_ch // 2)
        
        layers = []
        
        # Light expansion
        if in_ch != hidden:
            layers.extend([
                nn.Conv2d(in_ch, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(inplace=True),
            ])
        else:
            hidden = in_ch
        
        # Depthwise
        layers.extend([
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        ])
        
        # SE
        if use_se:
            layers.append(SqueezeExcitation(hidden))
        
        # Projection
        layers.extend([
            nn.Conv2d(hidden, out_ch, 1, bias=False),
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
            nn.ReLU(inplace=True),
        )
        
        self.block1 = LightIBBlock(32, 64, stride=2, use_se=False)
        self.block2 = LightIBBlock(64, 64, stride=1, use_se=False)
        self.block3 = LightIBBlock(64, 128, stride=2, use_se=False)
        self.block4 = LightIBBlock(128, 128, stride=1, use_se=False)
        self.block5 = LightIBBlock(128, 128, stride=1, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        return self.head(x)


def build_model() -> nn.Module:
    return LightIBNet()


loss_fn = nn.CrossEntropyLoss()