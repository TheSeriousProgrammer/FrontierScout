"""
Aggressive width scaling with 7 IB blocks.

This architecture explores wider channels throughout:
- Aggressive channel progression: 48→96→160→240
- 7 IB blocks for moderate depth
- SE attention in final 3 blocks
- 3x expansion ratio for efficiency

Target: 36.5%+ accuracy at ~2.3ms.

Inspirations:
- EfficientNet's compound scaling approach
- train_000020's proven architecture
- Memory H3: wider channels (48→96→160→240) with 8 UIB blocks

Changes from parent train_000020:
- Increased initial channels (40→48) for better feature extraction
- Wider middle stage (80→96)
- Wider final stage (192→240)
- Kept 7 blocks to balance depth and speed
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


class IBBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, 
                 expand_ratio: float = 3.0, use_se: bool = False) -> None:
        super().__init__()
        hidden_dim = int(in_ch * expand_ratio)
        self.use_residual = stride == 1 and in_ch == out_ch
        
        layers = []
        
        # Expansion
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        
        # Depthwise
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        
        # Squeeze-excitation (optional)
        if use_se:
            layers.append(SqueezeExcitation(hidden_dim))
        
        # Projection
        layers.extend([
            nn.Conv2d(hidden_dim, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        
        self.block = nn.Sequential(*layers)
        
        if not self.use_residual and (stride != 1 or in_ch != out_ch):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return out + x
        elif self.shortcut is not None:
            return out + self.shortcut(x)
        return out


class WideIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU6(inplace=True),
        )
        
        # Stage 1: No downsampling, no SE
        self.stage1 = IBBlock(48, 96, stride=1, expand_ratio=3.0, use_se=False)
        
        # Stage 2: Downsample, no SE
        self.stage2 = IBBlock(96, 160, stride=2, expand_ratio=3.0, use_se=False)
        self.stage3 = IBBlock(160, 160, stride=1, expand_ratio=3.0, use_se=False)
        
        # Stage 3: Downsample, SE in final 3
        self.stage4 = IBBlock(160, 240, stride=2, expand_ratio=3.0, use_se=True)
        self.stage5 = IBBlock(240, 240, stride=1, expand_ratio=3.0, use_se=True)
        
        # Stage 4: Final refinement with SE
        self.stage6 = IBBlock(240, 240, stride=1, expand_ratio=3.0, use_se=True)
        self.stage7 = IBBlock(240, 240, stride=1, expand_ratio=3.0, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(240, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.stage7(x)
        return self.head(x)


def build_model() -> nn.Module:
    return WideIBNet()


loss_fn = nn.CrossEntropyLoss()