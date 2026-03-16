"""
Hybrid ultra-light IB architecture combining speed with IB capacity.

This architecture merges train_000011's ultra-light structure with IB expansion,
targeting the 20-25% accuracy range with sub-0.2ms inference.

Inspirations:
- train_000011's proven ultra-light + SE pattern (16.82%, 0.075ms)
- Generation 3 finding: IB expansion essential for CIFAR-100 capacity
- train_000012's successful light expansion (22.68%, 0.134ms)

Changes from parent train_000011:
- Added IB expansion (3x) to all blocks
- Increased channels moderately (24→48→96)
- Added one more block for depth (5→6 blocks)
- SE in final 2 blocks for channel recalibration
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
    """Lightweight IB block for efficient inference."""
    
    def __init__(
        self, 
        in_ch: int, 
        out_ch: int, 
        stride: int = 1, 
        exp_ratio: float = 3.0,
        use_se: bool = False
    ) -> None:
        super().__init__()
        mid_ch = int(in_ch * exp_ratio)
        self.use_residual = stride == 1 and in_ch == out_ch
        
        # Expansion
        layers = []
        if exp_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        
        # Depthwise
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, 3, stride, 1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        ])
        
        # SE
        if use_se:
            layers.append(SqueezeExcitation(mid_ch))
        
        # Projection
        layers.extend([
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        
        self.block = nn.Sequential(*layers)
        
        if not self.use_residual and in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            out = out + x
        elif self.shortcut is not None:
            out = out + self.shortcut(x)
        return out


class HybridLightIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        
        # Progressive channels with light IB
        self.block1 = LightIBBlock(24, 48, stride=2, exp_ratio=3.0, use_se=False)
        self.block2 = LightIBBlock(48, 48, stride=1, exp_ratio=3.0, use_se=False)
        self.block3 = LightIBBlock(48, 96, stride=2, exp_ratio=3.0, use_se=False)
        self.block4 = LightIBBlock(96, 96, stride=1, exp_ratio=3.0, use_se=False)
        self.block5 = LightIBBlock(96, 128, stride=1, exp_ratio=3.0, use_se=True)
        self.block6 = LightIBBlock(128, 128, stride=1, exp_ratio=3.0, use_se=True)
        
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
        x = self.block6(x)
        return self.head(x)


def build_model() -> nn.Module:
    return HybridLightIBNet()


loss_fn = nn.CrossEntropyLoss()