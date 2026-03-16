"""
Candidate 11: ConvNeXt-Lite 7x7 Downsampled
Inspiration: ConvNeXt macro architecture adapted dynamically for low-latency CPU targets.
Changes: Employs `7x7 Depthwise -> BatchNorm -> 1x1 Expand(x4) -> ReLU -> 1x1 Squeeze` mapping. Heavily optimizes inter-stage standard spatial downsampling away in favor of factorized linear depthwise projections. Keeps representations incredibly wide with minimal compute penalty.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ConvNeXtLiteBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * expansion, 1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.pw2 = nn.Conv2d(dim * expansion, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))

def ds_down(in_ch: int, out_ch: int) -> nn.Module:
    # A fast linear depthwise projection mimicking 2x2 Conv downsampling without dense FLOP overlaps
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.Conv2d(in_ch, out_ch, 1, bias=False),
        nn.BatchNorm2d(out_ch)
    )

class ConvNeXt7x7(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = nn.Sequential(*[ConvNeXtLiteBlock(32) for _ in range(1)])
        self.down1 = ds_down(32, 64)
        
        self.stage2 = nn.Sequential(*[ConvNeXtLiteBlock(64) for _ in range(2)])
        self.down2 = ds_down(64, 128)
        
        self.stage3 = nn.Sequential(*[ConvNeXtLiteBlock(128) for _ in range(3)])
        self.down3 = ds_down(128, 256)
        
        self.stage4 = nn.Sequential(*[ConvNeXtLiteBlock(256) for _ in range(1)])
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(256, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        x = self.down3(x)
        x = self.stage4(x)
        return self.head(x)

def build_model() -> nn.Module:
    return ConvNeXt7x7()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)