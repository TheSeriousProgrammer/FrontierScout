"""
Candidate 8: Fast Residual Depthwise (ResNet-V1-Lite)
Inspiration: Combination of Candidate 3's high speed and ResNet's convergence stability.
Changes: Augmented standard Depthwise Separable connections with skip (residual) connections whenever stride=1 and channels match. This aims to secure deeper network gradient stability without utilizing computationally wasteful pointwise expansions.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ResDepthwiseSeparable(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.stride = stride
        self.in_ch = in_ch
        self.out_ch = out_ch
        
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, stride=stride, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.depthwise(x)))
        out = self.bn2(self.pointwise(out))
        if self.stride == 1 and self.in_ch == self.out_ch:
            out = out + x
        return self.relu(out)

class ResDWNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            ResDepthwiseSeparable(32, 64, stride=1),
            ResDepthwiseSeparable(64, 64, stride=1),
            
            ResDepthwiseSeparable(64, 128, stride=2),
            ResDepthwiseSeparable(128, 128, stride=1),
            
            ResDepthwiseSeparable(128, 256, stride=2),
            ResDepthwiseSeparable(256, 256, stride=1),
            ResDepthwiseSeparable(256, 256, stride=1),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(256, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_model() -> nn.Module:
    return ResDWNet()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)