"""
Candidate 6: MobileNetV2-UltraLite
Inspiration: Candidate 4 (MobileNetV2 Lite).
Changes: Reduced the expansion ratio from 4 to 2 to minimize the computationally expensive pointwise operations. Adjusted channel widths to maintain capacity while enforcing a strict latency budget. Exploring an intermediate point between Candidate 3 and Candidate 4, yielding high accuracy while stripping CPU bulk.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class InvertedResidual(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, expansion: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        hid_ch = in_ch * expansion
        self.use_res = (self.stride == 1 and in_ch == out_ch)
        
        layers = []
        if expansion != 1:
            layers.extend([
                nn.Conv2d(in_ch, hid_ch, 1, bias=False),
                nn.BatchNorm2d(hid_ch),
                nn.ReLU(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hid_ch, hid_ch, 3, stride=stride, padding=1, groups=hid_ch, bias=False),
            nn.BatchNorm2d(hid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ])
        self.conv = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)

class MobileNetV2UltraLite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            
            InvertedResidual(24, 32, 2, 1),
            InvertedResidual(32, 64, 2, 2),
            InvertedResidual(64, 96, 2, 2),
            InvertedResidual(96, 128, 2, 1),
            InvertedResidual(128, 160, 2, 1),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(160, 100)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_model() -> nn.Module:
    return MobileNetV2UltraLite()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)