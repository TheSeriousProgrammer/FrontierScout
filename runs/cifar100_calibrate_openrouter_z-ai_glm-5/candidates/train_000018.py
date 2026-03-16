"""
Pure depthwise separable architecture with 8 blocks and strategic SE.

This architecture combines lessons from multiple parents:
- Pure DW blocks without IB expansion (simpler and faster)
- 8 blocks for depth (from train_000002's residual pattern)
- Progressive channels: 32→48→64→96→128→192
- SE in final 3 blocks only (lesson from Gen 2)
- NO extra_dw (reduces complexity)

Target: ~28% accuracy at ~1ms.

Inspirations:
- train_000002's ResNet-style DW design (23.85%, 0.70ms)
- train_000012's progressive channel growth
- MobileNetV1's pure DW efficiency

Changes from parent train_000002:
- Increased depth from 4 blocks to 8 blocks
- Added SE in final 3 blocks for channel recalibration
- More aggressive channel progression (32→192 vs 32→256)
- Residual connections throughout
- Simpler DW design without IB expansion overhead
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


class DepthWiseNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 32→48, no SE
        self.block1 = DWBlock(32, 48, stride=1, use_se=False)
        self.block2 = DWBlock(48, 48, stride=1, use_se=False)
        
        # Stage 2: 48→96, no SE
        self.block3 = DWBlock(48, 96, stride=2, use_se=False)
        self.block4 = DWBlock(96, 96, stride=1, use_se=False)
        
        # Stage 3: 96→192, SE enabled in all
        self.block5 = DWBlock(96, 192, stride=2, use_se=True)
        self.block6 = DWBlock(192, 192, stride=1, use_se=True)
        self.block7 = DWBlock(192, 192, stride=1, use_se=True)
        self.block8 = DWBlock(192, 192, stride=1, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(192, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        return self.head(x)


def build_model() -> nn.Module:
    return DepthWiseNet()


loss_fn = nn.CrossEntropyLoss()