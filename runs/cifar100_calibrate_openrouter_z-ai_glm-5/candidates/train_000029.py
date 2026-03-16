"""
Bridge architecture between ultra-light and full IB designs.

This architecture fills the gap between train_000011 and full IB models:
- 6 light IB blocks with 2x expansion (efficient)
- Moderate channels: 32→64→128→160
- SE attention in final 2 blocks only
- Target: ~0.8ms inference with 28%+ accuracy

Target: Bridge the accuracy-speed gap between ultra-light and medium models.

Inspirations:
- train_000011's ultra-light approach (16.82%, 0.075ms)
- train_000012's light expansion success (22.68%, 0.134ms)
- train_000020's IB architecture

Changes from parent train_000011:
- Converted DW blocks to light IB blocks (2x expansion)
- Increased depth (5→6 blocks)
- Added SE in final 2 blocks
- Moderate channel increase (24→32→64→128→160)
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
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, 
                 expand_ratio: float = 2.0, use_se: bool = False) -> None:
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


class BridgeIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # Stage 1: No downsampling, no SE
        self.stage1 = LightIBBlock(32, 64, stride=1, expand_ratio=2.0, use_se=False)
        
        # Stage 2: Downsample, no SE
        self.stage2 = LightIBBlock(64, 128, stride=2, expand_ratio=2.0, use_se=False)
        self.stage3 = LightIBBlock(128, 128, stride=1, expand_ratio=2.0, use_se=False)
        
        # Stage 3: Downsample, SE in final 2
        self.stage4 = LightIBBlock(128, 160, stride=2, expand_ratio=2.0, use_se=False)
        self.stage5 = LightIBBlock(160, 160, stride=1, expand_ratio=2.0, use_se=True)
        
        # Stage 4: Final refinement with SE
        self.stage6 = LightIBBlock(160, 160, stride=1, expand_ratio=2.0, use_se=True)
        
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
        x = self.stage6(x)
        return self.head(x)


def build_model() -> nn.Module:
    return BridgeIBNet()


loss_fn = nn.CrossEntropyLoss()