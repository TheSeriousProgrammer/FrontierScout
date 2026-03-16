"""
Candidate 13: MobileNetV1 Asymmetric Deep + Residuals
Inspiration: Pure Depthwise-Separable convolutions.
Changes: Injects standard residual shortcut bindings directly into MobileNetV1's otherwise fragile 1-dimensional sequential stack. Executes aggressively deep combinations across its minimized spatial resolutions while maintaining a `stride 1` stem input allowing maximal retention of context resolution logic.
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

class MobileNetV1DeepRes(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Target Stride 1 directly to optimize visual accuracy capture vs speed loss factor
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = nn.Sequential(
            ResDSConv(48, 48, stride=1),
            ResDSConv(48, 48, stride=1)
        )
        
        self.stage2 = nn.Sequential(
            ResDSConv(48, 96, stride=2),
            ResDSConv(96, 96, stride=1),
            ResDSConv(96, 96, stride=1)
        )
        
        self.stage3 = nn.Sequential(
            ResDSConv(96, 192, stride=2),
            ResDSConv(192, 192, stride=1),
            ResDSConv(192, 192, stride=1),
            ResDSConv(192, 192, stride=1),
            ResDSConv(192, 192, stride=1)
        )
        
        self.stage4 = nn.Sequential(
            ResDSConv(192, 384, stride=2),
            ResDSConv(384, 384, stride=1),
            ResDSConv(384, 384, stride=1)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(384, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)

def build_model() -> nn.Module:
    return MobileNetV1DeepRes()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)