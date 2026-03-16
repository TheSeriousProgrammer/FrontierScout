"""
Ultra-lightweight architecture designed to beat seed in both accuracy and speed.

This architecture uses:
- Minimal depthwise separable layers (4 blocks total)
- Small channel counts (16-64)
- No SE attention to minimize overhead
- Aggressive pooling to reduce spatial dimensions quickly

Target: Beat seed (12.22% acc, 0.05ms) while maintaining fast inference.

Changes from seed:
- Added depthwise separable convolutions for efficiency
- Implemented residual connections for better gradients
- Added BatchNorm for training stability
- Used progressive pooling for spatial reduction
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        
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
        
        if self.use_residual:
            out = out + identity
        elif self.shortcut is not None:
            out = out + self.shortcut(identity)
        
        return self.relu(out)


class UltraLightNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        
        self.block1 = DWBlock(16, 32, stride=2)
        self.block2 = DWBlock(32, 32, stride=1)
        self.block3 = DWBlock(32, 64, stride=2)
        self.block4 = DWBlock(64, 64, stride=1)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.head(x)


def build_model() -> nn.Module:
    return UltraLightNet()


loss_fn = nn.CrossEntropyLoss()