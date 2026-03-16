"""
Bridge architecture with wider channels for improved mid-tier performance.

This architecture enhances train_000035's bridge design with:
- Wider stem (44→48) and mid-channels (88→96, 140→150)
- Maintained 7 blocks with SE in final 3
- 3x expansion for efficient capacity

Inspirations:
- train_000035's successful bridge concept (32.29%, 1.11ms)
- Gen 6 lesson: 48-channel stem is optimal
- Gen 6 lesson: moderate width (≤256 final) is sweet spot

Changes from parent train_000035:
- Wider channels: 44→96→150→200 (vs 44→88→140→200)
- Increased stem to 48 for better initial features
- Optimized block distribution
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
    """Unified Inverted Bottleneck block with optional SE."""
    
    def __init__(
        self, 
        in_ch: int, 
        out_ch: int, 
        stride: int = 1, 
        exp_ratio: float = 3.0,
        use_se: bool = False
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


class WiderBridgeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        
        # Stage 1: 48→96
        self.block1 = UIBBlock(48, 96, stride=2, exp_ratio=3.0, use_se=False)
        self.block2 = UIBBlock(96, 96, stride=1, exp_ratio=3.0, use_se=False)
        
        # Stage 2: 96→150
        self.block3 = UIBBlock(96, 150, stride=2, exp_ratio=3.0, use_se=False)
        self.block4 = UIBBlock(150, 150, stride=1, exp_ratio=3.0, use_se=False)
        
        # Stage 3: 150→200, SE enabled
        self.block5 = UIBBlock(150, 200, stride=1, exp_ratio=3.0, use_se=True)
        self.block6 = UIBBlock(200, 200, stride=1, exp_ratio=3.0, use_se=True)
        self.block7 = UIBBlock(200, 200, stride=1, exp_ratio=3.0, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(200, 100),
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
    return WiderBridgeNet()


loss_fn = nn.CrossEntropyLoss()