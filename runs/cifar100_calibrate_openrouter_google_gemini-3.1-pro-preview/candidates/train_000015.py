"""
Candidate 15: Ultra-Micro ResDSNet
Inspiration: Finding the absolute true basement mathematical limit capable of CPU speeds near 0.02 ~ 0.015ms.
Changes: Comprises exactly 5 standalone residual depthwise-separable connections combined with wide final endpoint pooling channel metrics.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ResDSConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.use_res = (in_ch == out_ch and stride == 1)
        
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.dw(x)))
        out = self.bn2(self.pw(out))
        if self.use_res:
            out += x
        return self.relu(out)

class UltraMicroNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Start heavily optimized stride compression -> 16x16 immediate resolution
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 16x16 Stage
            ResDSConv(32, 64, stride=1),
            
            # 8x8 Stage + Residual 
            ResDSConv(64, 128, stride=2),
            ResDSConv(128, 128, stride=1),
            
            # 4x4 Stage + Residual
            ResDSConv(128, 256, stride=2),
            ResDSConv(256, 256, stride=1),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(256, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_model() -> nn.Module:
    return UltraMicroNet()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)