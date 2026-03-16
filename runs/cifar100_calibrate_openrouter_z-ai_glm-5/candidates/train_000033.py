"""
Balanced width-depth hybrid for optimal accuracy-speed tradeoff.

This architecture explores a middle ground between train_000027's wide 7-block
design and train_000026's narrower 8-block design. Uses 52→104→170→256 channels
with 8 blocks, aiming for the sweet spot of ~39% at optimal speed.

Inspirations:
- train_000027's width-first success
- train_000021's excellent tradeoff profile (35.06%, 1.93ms)
- Gen 5 hypothesis: optimal progression is ~50→100→170→260

Changes from parent train_000027:
- Moderate width increase: 52→104→170→256 (vs 48→96→160→240)
- Extended to 8 blocks for depth
- SE in final 4 blocks for maximum recalibration
- Optimized stride pattern (2 blocks per stage)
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


class HybridIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 52, 3, padding=1, bias=False),
            nn.BatchNorm2d(52),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 52→104, stride=2
        self.block1 = UIBBlock(52, 104, stride=2, exp_ratio=3.0, use_se=False, extra_dw=True)
        self.block2 = UIBBlock(104, 104, stride=1, exp_ratio=3.0, use_se=False, extra_dw=False)
        
        # Stage 2: 104→170, stride=2
        self.block3 = UIBBlock(104, 170, stride=2, exp_ratio=3.0, use_se=True, extra_dw=True)
        self.block4 = UIBBlock(170, 170, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
        # Stage 3: 170→256
        self.block5 = UIBBlock(170, 256, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block6 = UIBBlock(256, 256, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block7 = UIBBlock(256, 256, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block8 = UIBBlock(256, 256, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 100),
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
    return HybridIBNet()


loss_fn = nn.CrossEntropyLoss()