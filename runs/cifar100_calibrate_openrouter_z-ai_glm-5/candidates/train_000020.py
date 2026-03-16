"""
Deeper inverted bottleneck with aggressive channel growth.

This architecture builds on train_000008's design:
- 7 IB blocks with 3x expansion (efficient)
- Aggressive progressive channels: 40→80→128→192
- SE in final 2 blocks only
- NO extra_dw (keeps inference fast)
- Strong stem with 40 channels

Target: ~30% accuracy at ~1.5ms.

Inspirations:
- train_000008's successful 33.05% at 2.18ms
- train_000009's channel progression pattern
- MobileNetV2's inverted bottleneck efficiency

Changes from parent train_000008:
- Added 1 more block (6→7) for depth
- Increased initial channels (32→40) for better feature extraction
- Increased final channels (128→192) for capacity
- Removed extra_dw entirely for speed
- SE in final 2 blocks (proven pattern)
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


class DeepIBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU6(inplace=True),
        )
        
        # Stage 1: No downsampling, no SE
        self.stage1 = IBBlock(40, 80, stride=1, expand_ratio=3.0, use_se=False)
        
        # Stage 2: Downsample, no SE
        self.stage2 = IBBlock(80, 128, stride=2, expand_ratio=3.0, use_se=False)
        self.stage3 = IBBlock(128, 128, stride=1, expand_ratio=3.0, use_se=False)
        
        # Stage 3: Downsample, SE in final 2
        self.stage4 = IBBlock(128, 192, stride=2, expand_ratio=3.0, use_se=True)
        self.stage5 = IBBlock(192, 192, stride=1, expand_ratio=3.0, use_se=True)
        
        # Stage 4: Final refinement with SE
        self.stage6 = IBBlock(192, 192, stride=1, expand_ratio=3.0, use_se=True)
        self.stage7 = IBBlock(192, 192, stride=1, expand_ratio=3.0, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(192, 100),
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
    return DeepIBNet()


loss_fn = nn.CrossEntropyLoss()