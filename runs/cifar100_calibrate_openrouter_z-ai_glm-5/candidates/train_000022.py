"""
Optimized ultra-lightweight architecture targeting speed-accuracy balance.

This architecture refines train_000006 with better channel progression and
minimal SE, attempting to beat seed (12.22%, 0.05ms) in both metrics.

Inspirations:
- train_000006's proven ultra-lightweight design (12.92%, 0.034ms)
- train_000011's successful SE integration (16.82%, 0.075ms)
- Generation 1 lesson: SE in final block provides ~30% accuracy boost

Changes from parent train_000006:
- Optimized channel progression: 16→32→48→64 (was 16→32→64)
- Added SE in final block only (minimal overhead, maximum gain)
- Increased initial channels for better feature extraction
- Kept 4 blocks for speed efficiency
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    """Lightweight SE with higher reduction for minimal overhead."""
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid_ch = max(channels // reduction, 4)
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
        self.se = SqueezeExcitation(out_ch, reduction=8) if use_se else None
        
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


class UltraLightOptNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 20, 3, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
        )
        
        # Progressive channels with SE only in final block
        self.block1 = DWBlock(20, 32, stride=2, use_se=False)
        self.block2 = DWBlock(32, 48, stride=1, use_se=False)
        self.block3 = DWBlock(48, 64, stride=2, use_se=False)
        self.block4 = DWBlock(64, 80, stride=1, use_se=True)  # SE for final refinement
        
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
    return UltraLightOptNet()


loss_fn = nn.CrossEntropyLoss()