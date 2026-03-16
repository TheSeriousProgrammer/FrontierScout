"""
Candidate 7: MobileNetV1-Wider
Inspiration: Candidate 3 (MobileNetIsh).
Changes: We purely increase the depthwise separable network's width to expand representation. Since Candidate 3 sits at extremely low latency (~0.028ms), we have headroom below 0.06ms to invest FLOPs strictly into wide pointwise convolutions rather than structural depth. 
"""
from __future__ import annotations

import torch
import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, stride=stride, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x

class MobileNetIshWide(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            DepthwiseSeparableConv(32, 64, stride=1),
            DepthwiseSeparableConv(64, 128, stride=2),
            
            # Widen aggressively
            DepthwiseSeparableConv(128, 256, stride=1),
            DepthwiseSeparableConv(256, 256, stride=2),
            DepthwiseSeparableConv(256, 384, stride=1),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(384, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_model() -> nn.Module:
    return MobileNetIshWide()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)