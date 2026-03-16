"""
Extended UIB architecture with 8 blocks targeting 35%+ accuracy.

This architecture extends train_000009's successful UIB design:
- 8 UIB blocks with 4x expansion (proven effective)
- Progressive channels: 32→64→128→192→256
- SE in final 3 blocks only
- extra_dw ONLY in downsampling blocks (stride=2)
- Wider final channels for capacity

Target: 35%+ accuracy at ~3-4ms.

Inspirations:
- train_000009's excellent 33.52% UIB performance
- MobileNetV4's Universal Inverted Bottleneck
- EfficientNet's compound scaling

Changes from parent train_000009:
- Added 2 more blocks (6→8) for depth
- Increased final channels (192→256) for capacity
- Added extra stage for smoother progression
- Maintained extra_dw only in downsampling blocks
- SE in final 3 blocks instead of 2 for better recalibration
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
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, 
                 expand_ratio: float = 4.0, extra_dw: bool = False, 
                 use_se: bool = False) -> None:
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
        
        # Extra depthwise (optional, for larger receptive field)
        if extra_dw:
            layers.extend([
                nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        
        # Main depthwise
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


class UIBClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        
        # Stage 1: No extra_dw, no SE
        self.stage1 = UIBBlock(32, 64, stride=1, expand_ratio=4.0, extra_dw=False, use_se=False)
        self.stage2 = UIBBlock(64, 64, stride=1, expand_ratio=4.0, extra_dw=False, use_se=False)
        
        # Stage 2: Extra_dw for downsampling, no SE
        self.stage3 = UIBBlock(64, 128, stride=2, expand_ratio=4.0, extra_dw=True, use_se=False)
        self.stage4 = UIBBlock(128, 128, stride=1, expand_ratio=4.0, extra_dw=False, use_se=False)
        
        # Stage 3: Extra_dw for downsampling, SE enabled
        self.stage5 = UIBBlock(128, 192, stride=2, expand_ratio=4.0, extra_dw=True, use_se=True)
        self.stage6 = UIBBlock(192, 192, stride=1, expand_ratio=4.0, extra_dw=False, use_se=True)
        
        # Stage 4: Final stage with SE
        self.stage7 = UIBBlock(192, 256, stride=2, expand_ratio=4.0, extra_dw=True, use_se=True)
        self.stage8 = UIBBlock(256, 256, stride=1, expand_ratio=4.0, extra_dw=False, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 100),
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
        x = self.stage8(x)
        return self.head(x)


def build_model() -> nn.Module:
    return UIBClassifier()


loss_fn = nn.CrossEntropyLoss()