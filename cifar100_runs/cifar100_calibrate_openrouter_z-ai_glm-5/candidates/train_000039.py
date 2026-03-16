"""
Enhanced hybrid ultra-light for improved mid-tier accuracy.

This architecture bridges ultra-light and bridge models:
- Wider channels: 28→56→112→160 (vs train_000024's 24→48→96→128)
- 6 light IB blocks with 2.5x expansion
- SE in final 2 blocks for minimal overhead

Inspirations:
- train_000024's hybrid concept (26.75%, 0.44ms)
- Gen 6 lesson: moderate width increases help accuracy
- train_000012's light IB pattern (22.68%, 0.134ms)

Changes from parent train_000024:
- Wider channels throughout for better capacity
- Reduced expansion to 2.5x (from 3x) for speed
- 6 blocks (vs 5 in parent) for slightly more depth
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
        exp_ratio: float = 2.5,
        use_se: bool = False
    ) -> None:
        super().__init__()
        mid_ch = int(in_ch * exp_ratio)
        self.use_residual = stride == 1 and in_ch == out_ch
        
        layers = []
        if exp_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, 3, stride, 1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        ])
        
        if use_se:
            layers.append(SqueezeExcitation(mid_ch))
        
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


class EnhancedHybridLightNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 28, 3, padding=1, bias=False),
            nn.BatchNorm2d(28),
            nn.ReLU(inplace=True),
        )
        
        # Progressive channels with light IB
        self.block1 = LightIBBlock(28, 56, stride=2, exp_ratio=2.5, use_se=False)
        self.block2 = LightIBBlock(56, 56, stride=1, exp_ratio=2.5, use_se=False)
        self.block3 = LightIBBlock(56, 112, stride=2, exp_ratio=2.5, use_se=False)
        self.block4 = LightIBBlock(112, 112, stride=1, exp_ratio=2.5, use_se=False)
        self.block5 = LightIBBlock(112, 160, stride=1, exp_ratio=2.5, use_se=True)
        self.block6 = LightIBBlock(160, 160, stride=1, exp_ratio=2.5, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, 100),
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
    return EnhancedHybridLightNet()


loss_fn = nn.CrossEntropyLoss()