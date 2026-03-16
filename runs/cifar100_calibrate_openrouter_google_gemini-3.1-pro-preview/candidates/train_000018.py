"""
Candidate 18: Pure Sequential Depthwise-Pointwise (Non-Residual)
Inspiration: Residual streams require memory reads for tensor addition, which take fractional CPU time. MobileNetV1 pure sequential stacks avoid this.
Changes: Uses strictly sequential Large-Kernel (5x5) Depthwise -> Pointwise transformations. Bypasses all bottleneck designs and residual additions to optimize entirely for pure linear memory traversal unhindered by parallel variable states. 
"""
from __future__ import annotations
import torch
import torch.nn as nn

class DWSeqBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Large kernel depthwise
            nn.Conv2d(in_ch, in_ch, kernel_size=5, stride=stride, padding=2, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            # Pointwise
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        
        self.features = nn.Sequential(
            DWSeqBlock(16, 32, stride=1),   # 16x16
            DWSeqBlock(32, 64, stride=2),   # 8x8
            DWSeqBlock(64, 64, stride=1),   # 8x8
            DWSeqBlock(64, 128, stride=2),  # 4x4
            DWSeqBlock(128, 256, stride=1)  # 4x4
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)