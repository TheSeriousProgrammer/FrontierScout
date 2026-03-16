"""
Enhanced DW architecture with IB expansion for improved feature capacity.

This architecture evolves train_000018 by adding inverted bottleneck expansion,
which was proven essential for CIFAR-100 capacity (IB designs achieved 35.79%
vs pure DW's 24.62% in Generation 3).

Inspirations:
- train_000018's 8-block depth structure
- train_000019/020's proven IB expansion pattern
- MobileNetV2's inverted residual design

Changes from parent train_000018:
- Added IB expansion (3x) to all blocks for better feature representation
- Kept parent's channel progression: 32→48→96→192
- Kept SE in final 3 blocks as per parent's successful pattern
- Added extra_dw in stride=2 blocks for better spatial feature extraction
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
        
        # Expansion phase (skip if exp_ratio=1 and in_ch == mid_ch)
        if exp_ratio != 1 or mid_ch != in_ch:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        
        # Depthwise phase
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, 3, stride, 1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        ])
        
        # Extra depthwise for downsampling blocks
        if extra_dw and stride == 2:
            layers.extend([
                nn.Conv2d(mid_ch, mid_ch, 3, 1, 1, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        
        # SE
        if use_se:
            layers.append(SqueezeExcitation(mid_ch))
        
        # Projection phase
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


class IBDepthWiseNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 32→48, no SE
        self.block1 = UIBBlock(32, 48, stride=1, exp_ratio=3.0, use_se=False, extra_dw=False)
        self.block2 = UIBBlock(48, 48, stride=1, exp_ratio=3.0, use_se=False, extra_dw=False)
        
        # Stage 2: 48→96, extra_dw for downsampling
        self.block3 = UIBBlock(48, 96, stride=2, exp_ratio=3.0, use_se=False, extra_dw=True)
        self.block4 = UIBBlock(96, 96, stride=1, exp_ratio=3.0, use_se=False, extra_dw=False)
        
        # Stage 3: 96→192, SE enabled
        self.block5 = UIBBlock(96, 192, stride=2, exp_ratio=3.0, use_se=True, extra_dw=True)
        self.block6 = UIBBlock(192, 192, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block7 = UIBBlock(192, 192, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block8 = UIBBlock(192, 192, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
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
    return IBDepthWiseNet()


loss_fn = nn.CrossEntropyLoss()