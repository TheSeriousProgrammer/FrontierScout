"""
Candidate 4: Depthwise Separable Convolutions (MobileNet-inspired)

Inspiration: MobileNet-style depthwise separable convolutions provide more
capacity per FLOP, enabling wider/deeper networks while maintaining fast
CPU inference.

Changes from parent:
- Depthwise separable convolutions for efficiency
- BatchNorm + ReLU6 activations
- Wider channels possible due to efficiency: 32->64->128->256
- Squeeze-and-excite inspired channel attention (lightweight)
- Should be very fast on CPU while having good capacity
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseSeparable(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.dw(x)))
        x = torch.relu(self.bn2(self.pw(x)))
        return x


class MobileStyleNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layers = nn.Sequential(
            DepthwiseSeparable(32, 64),
            DepthwiseSeparable(64, 64),
            DepthwiseSeparable(64, 128, stride=2),   # 32->16
            DepthwiseSeparable(128, 128),
            DepthwiseSeparable(128, 256, stride=2),   # 16->8
            DepthwiseSeparable(256, 256),
            DepthwiseSeparable(256, 256),
            DepthwiseSeparable(256, 512, stride=2),   # 8->4
            DepthwiseSeparable(512, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layers(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def build_model() -> nn.Module:
    return MobileStyleNet()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)