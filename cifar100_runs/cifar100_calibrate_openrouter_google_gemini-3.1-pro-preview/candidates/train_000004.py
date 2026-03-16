"""
Candidate 4: Inverted Residual Blocks.
Inspiration: MobileNetV2.
Changes: Uses inverted residual blocks with expansion factors and linear bottlenecks. This allows internal channel sizes to temporarily expand yielding higher expressiveness and immediately projecting back minimizing network-wide parameter waste.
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
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hid_ch, hid_ch, 3, stride=stride, padding=1, groups=hid_ch, bias=False),
            nn.BatchNorm2d(hid_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ])
        self.conv = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)

class MobileNetV2Lite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 4, 2),
            InvertedResidual(64, 96, 4, 2),
            InvertedResidual(96, 128, 4, 1),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 100)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_model() -> nn.Module:
    return MobileNetV2Lite()


loss_fn = nn.CrossEntropyLoss()