"""
Ultra-lightweight pure DW architecture targeting sub-0.05ms inference.

This architecture strips back to basics from train_000011:
- Pure depthwise separable convolutions (no inverted bottleneck expansion)
- NO squeeze-excitation (identified as speed bottleneck)
- 4 DW blocks: 24→48→64→80 channels
- Residual connections throughout for gradient flow
- Progressive stride pattern: 1-2-2-1

Target: >12.92% accuracy at <0.05ms to beat seed in BOTH metrics.

Inspirations:
- train_000006's proven ultra-lightweight design (seed beater)
- train_000011's progressive channel growth pattern
- MobileNetV1's pure DW approach (simpler and faster than IB)

Changes from parent train_000011:
- Removed SE entirely (was the inference bottleneck at 0.075ms)
- Reduced channels in final block (96→80) for speed
- Added one more block for depth without expansion overhead
- Pure DW design eliminates expansion layer cost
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
            nn.Conv2d(3, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        
        self.block1 = DWBlock(24, 48, stride=2)
        self.block2 = DWBlock(48, 64, stride=2)
        self.block3 = DWBlock(64, 80, stride=1)
        self.block4 = DWBlock(80, 80, stride=1)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(80, 100),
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