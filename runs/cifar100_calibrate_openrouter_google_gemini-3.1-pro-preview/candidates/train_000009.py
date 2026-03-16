"""
Candidate 9: CPU-Optimized ConvNeXt-Lite
Inspiration: The ConvNeXt architecture downscaled significantly for extreme micro-budgets.
Changes: Utilizes large kernel (5x5) depthwise convolutions BEFORE the pointwise expansions. Excludes elements known to tax CPU operations independently (LayerNorm, GELU, Squeeze-Excitation). Substituted completely mathematically with BatchNorm and ReLU to verify topological value independent of operator slowness.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ConvNeXtLiteBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        # Spatial Depthwise
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        
        hidden_dim = channels * expansion
        # Pointwise expand
        self.pw1 = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.act = nn.ReLU(inplace=True)
        
        # Pointwise shrink
        self.pw2 = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dwconv(x)
        x = self.bn1(x)
        
        x = self.pw1(x)
        x = self.bn2(x)
        x = self.act(x)
        
        x = self.pw2(x)
        x = self.bn3(x)
        
        return self.act(x + res)

class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)

class ConvNeXtLite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = ConvNeXtLiteBlock(32)
        
        self.down1 = Downsample(32, 64)
        self.stage2 = ConvNeXtLiteBlock(64)
        
        self.down2 = Downsample(64, 128)
        self.stage3 = nn.Sequential(
            ConvNeXtLiteBlock(128),
            ConvNeXtLiteBlock(128)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(128, 100)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.head(x)

def build_model() -> nn.Module:
    return ConvNeXtLite()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)