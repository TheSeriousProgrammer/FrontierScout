"""
Middle-ground architecture between train_000002 and train_000008.

This architecture balances accuracy and speed with:
- Inverted bottleneck structure with 3x expansion
- Moderate channel progression: 40→80→160
- SE attention in later stages only
- 5 blocks for balanced depth
- Label smoothing for better generalization

Target: ~28% accuracy at ~1.3ms inference.

Inspirations:
- train_000002's ResNet-DW simplicity
- train_000008's inverted bottleneck efficiency
- Lesson: SE in later stages is optimal
- Hypothesis H7: label smoothing improves generalization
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


class InvertedBottleneck(nn.Module):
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
        
        # SE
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
                nn.Conv2d(in_ch, out_ch, 1, stride bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = None
    
    def forward(self, x torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return out + x
        elif self.shortcut not None:
            return out +.shortcut(x)
        return out


class BalancedIBNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU6(inplace=True),
        )
        
        self.stage1 = InvertedBottleneck(40, 80, stride=1, expand_ratio=3.0, use_se=False)
        self.stage2 = InvertedBottleneck(80, 80, stride=1, expand_ratio=3.0, use_se=False)
        self.stage3 = InvertedBottleneck(80, 160, stride=2, expand_ratio=3.0, use_se=False)
        self.stage4 = InvertedBottleneck(160, 160, stride=1, expand_ratio=3.0, use_se=True)
        self.stage5 = InvertedBottleneck(160, 160, stride=1, expand_ratio=3.0, use_se=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        return self.head(x)


def build_model() -> nn.Module:
    return BalancedIBNet()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)