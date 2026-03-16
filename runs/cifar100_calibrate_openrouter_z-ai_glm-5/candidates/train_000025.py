"""
Deep UIB architecture with progressive channels for maximum accuracy.

This architecture extends the proven UIB pattern to 9 blocks with progressive
channel growth, targeting 36-38% accuracy.

Inspirations:
- train_000019's record-setting 8-block UIB architecture (37.37%)
- train_000020's aggressive channel growth strategy (35.79%)
- Generation 3 lesson: depth + width + strategic SE = success

Changes from proven patterns:
- Extended to 9 blocks for increased depth
- Progressive channels: 40→80→128→192→256 (following H4 hypothesis)
- 4x IB expansion throughout
- SE in final 4 blocks for maximum recalibration
- extra_dw in all stride=2 blocks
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
    """Unified Inverted Bottleneck block."""
    
    def __init__(
        self, 
        in_ch: int, 
        out_ch: int, 
        stride: int = 1, 
        exp_ratio: float = 4.0,
        use_se: bool = False,
        extra_dw: bool = False
    ) -> None:
        super().__init__()
        mid_ch = int(in_ch * exp_ratio)
        self.use_residual = stride == 1 and in_ch == out_ch
        
        layers = []
        
        # Expansion
        if exp_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, 1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        
        # Depthwise
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, 3, stride, 1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        ])
        
        # Extra depthwise
        if extra_dw:
            layers.extend([
                nn.Conv2d(mid_ch, mid_ch, 3, 1, 1, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
            ])
        
        # SE
        if use_se:
            layers.append(SqueezeExcitation(mid_ch))
        
        # Projection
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


class DeepUIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 40→80
        self.block1 = UIBBlock(40, 80, stride=1, exp_ratio=4.0, use_se=False, extra_dw=False)
        self.block2 = UIBBlock(80, 80, stride=1, exp_ratio=4.0, use_se=False, extra_dw=False)
        
        # Stage 2: 80→128
        self.block3 = UIBBlock(80, 128, stride=2, exp_ratio=4.0, use_se=False, extra_dw=True)
        self.block4 = UIBBlock(128, 128, stride=1, exp_ratio=4.0, use_se=False, extra_dw=False)
        
        # Stage 3: 128→192
        self.block5 = UIBBlock(128, 192, stride=2, exp_ratio=4.0, use_se=True, extra_dw=True)
        self.block6 = UIBBlock(192, 192, stride=1, exp_ratio=4.0, use_se=True, extra_dw=False)
        
        # Stage 4: 192→256
        self.block7 = UIBBlock(192, 256, stride=1, exp_ratio=4.0, use_se=True, extra_dw=False)
        self.block8 = UIBBlock(256, 256, stride=1, exp_ratio=4.0, use_se=True, extra_dw=False)
        self.block9 = UIBBlock(256, 256, stride=1, exp_ratio=4.0, use_se=True, extra_dw=False)
        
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
        x = self.block9(x)
        return self.head(x)


def build_model() -> nn.Module:
    return DeepUIBNet()


loss_fn = nn.CrossEntropyLoss()