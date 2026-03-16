"""
Ultra-lightweight improvement on train_000006 for beating seed in both metrics.

This architecture extends the winning ultra-light approach with:
- Slightly increased channels (24→48→96) for better feature extraction
- 5 DW blocks instead of 4 for additional depth
- Minimal SE attention in final block only for channel recalibration
- Residual connections throughout for gradient flow

Target: ~18% accuracy at <0.05ms inference time.

Inspirations:
- train_000006's proven ultra-lightweight design
- MobileNetV3's minimal SE usage pattern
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


class DWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = False) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.se = SqueezeExcitation(out_ch) if use_se else None
        
        if not self.use_residual and in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.dw(x)))
        out = self.bn2(self.pw(out))
        
        if self.se is not None:
            out = self.se(out)
        
        if self.use_residual:
            out = out + identity
        elif self.shortcut is not None:
            out = out + self.shortcut(identity)
        
        return self.relu(out)


class UltraLightPlusNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        
        self.block1 = DWBlock(24, 48, stride=2, use_se=False)
        self.block2 = DWBlock(48, 48, stride=1, use_se=False)
        self.block3 = DWBlock(48, 96, stride=2, use_se=False)
        self.block4 = DWBlock(96, 96, stride=1, use_se=False)
        self.block5 = DWBlock(96, 96, stride=1, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 100),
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
    return UltraLightNet()


loss_fn = nn.CrossEntropyLoss()