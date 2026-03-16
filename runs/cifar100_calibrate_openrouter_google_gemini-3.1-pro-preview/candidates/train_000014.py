"""
Candidate 14: MobileNetV2 Low-Expansion Mode
Inspiration: Fine-grained FLOP adjustment within Inverted Residual mappings.
Changes: Restricts all expansion limits downward systematically to an Expansion Factor of 3 instead of default 4. Directly reallocates the performance budget gained strictly into deeper continuous block staging to achieve highly tuned expressiveness.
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

class LowExpansionMobileNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        
        self.stage1 = nn.Sequential(
            InvertedResidual(32, 32, expansion=1, stride=1)
        )
        
        self.stage2 = nn.Sequential(
            InvertedResidual(32, 64, expansion=3, stride=2),
            InvertedResidual(64, 64, expansion=3, stride=1),
            InvertedResidual(64, 64, expansion=3, stride=1)
        )
        
        self.stage3 = nn.Sequential(
            InvertedResidual(64, 128, expansion=3, stride=2),
            InvertedResidual(128, 128, expansion=3, stride=1),
            InvertedResidual(128, 128, expansion=3, stride=1),
            InvertedResidual(128, 128, expansion=3, stride=1),
            InvertedResidual(128, 128, expansion=3, stride=1)
        )
        
        self.stage4 = nn.Sequential(
            InvertedResidual(128, 256, expansion=3, stride=1),
            InvertedResidual(256, 256, expansion=3, stride=1)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(256, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)

def build_model() -> nn.Module:
    return LowExpansionMobileNet()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)