"""
Super-wide UIB architecture pushing toward 40% accuracy.

This architecture extends train_000027's width-first philosophy with even
more aggressive channel growth. Gen 5 showed that wider channels (48→96→160→240)
outperformed deeper networks (8 blocks with 224 channels).

Inspirations:
- train_000027's record-setting 38.39% accuracy
- Gen 5 lesson: width scaling > depth scaling for CIFAR-100
- MobileNetV2's inverted bottleneck with proven 3x expansion

Changes from parent train_000027:
- Increased channels throughout: 56→112→180→280 (vs 48→96→160→240)
- Maintained 7-block depth (proven optimal with wide channels)
- SE in final 4 blocks (extended from 3 to maximize capacity utilization)
- extra_dw in both stride=2 blocks for receptive field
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
        
        # Expansion phase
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


class SuperWideIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 56, 3, padding=1, bias=False),
            nn.BatchNorm2d(56),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 56→112, stride=2, SE in final blocks
        self.block1 = UIBBlock(56, 112, stride=2, exp_ratio=3.0, use_se=False, extra_dw=True)
        self.block2 = UIBBlock(112, 112, stride=1, exp_ratio=3.0, use_se=False, extra_dw=False)
        
        # Stage 2: 112→180, stride=2
        self.block3 = UIBBlock(112, 180, stride=2, exp_ratio=3.0, use_se=True, extra_dw=True)
        self.block4 = UIBBlock(180, 180, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
        # Stage 3: 180→280, SE enabled
        self.block5 = UIBBlock(180, 280, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block6 = UIBBlock(280, 280, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        self.block7 = UIBBlock(280, 280, stride=1, exp_ratio=3.0, use_se=True, extra_dw=False)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(280, 100),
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
        return self.head(x)


def build_model() -> nn.Module:
    return SuperWideIBNet()


loss_fn = nn.CrossEntropyLoss()