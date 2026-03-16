"""
Extended depth with proven width progression.

This architecture combines train_000027's successful channel progression
(48→96→160→240) with additional depth (8 blocks instead of 7). Gen 5 showed
that width matters more than depth, but adding depth to an already-optimized
width design could push toward 40%.

Inspirations:
- train_000027's 38.39% record with 7 blocks
- Gen 5 lesson: combine width AND depth for maximum capacity
- train_000019's 8-block depth was effective with 256 channels

Changes from parent train_000027:
- Added 1 block (7→8 total) in final stage
- SE extended to final 4 blocks (from 3)
- Kept proven 48→96→160→240 channel progression
- Added extra_dw in stride=2 blocks for receptive field expansion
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


class UIBBlock(nn.Module):
    """Unified Inverted Bottleneck block with optional SE and extra_dw."""
    
    def __init__(
        self, 
        in_ch: int, 
        out_ch: int, 
        stride: int = 1, 
        exp_ratio: float = 3.0,
        use_se: bool = False,
        extra_dw: bool = False
    ) -> None:
        super().__init__()
        mid_ch = int(in_ch * exp_ratio)
        self.use_residual = stride == 1 and in_ch == out_ch
        
        layers = []
        
        if exp_ratio != 1 or mid_ch != in_ch:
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
        
        if extra_dw and stride == 2:
            layers.extend([
                nn.Conv2d(mid_ch, mid_ch, 3, 1, 1, groups=mid_ch, bias=False),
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


class ExtendedWideIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 48→96, stride=2
        self.block1 = UIBBlock(48, 96, stride=2, exp_ratio=3.0, use_se=False, extra_dw=True)
        self.block2 = UIBBlock(96, 96, stride=1, exp_ratio=3.0, use_se=False, extra_dw=False)
        
        # Stage 2: 96→160, stride=2
        self.block3 = UIBBlock(96, 160, stride=2, exp_ratio=3.0, use_se=True, extra_dw=True)
        self.block4 = UIBBlock(160, 160, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
        # Stage 3: 160→240, extended to 4 blocks
        self.block5 = UIBBlock(160, 240, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block6 = UIBBlock(240, 240, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block7 = UIBBlock(240, 240, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block8 = UIBBlock(240, 240, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(240, 100),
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
    return ExtendedWideIBNet()


loss_fn = nn.CrossEntropyLoss()