"""
Candidate 12: ConvNeXt-Lite 5x5 Deep Hardswish
Inspiration: Taking Candidate 11's architecture, slicing physical block parameters using 5x5 context scaling and x3 expansion, but aggressively increasing structural depth.
Changes: Shifts back down to a more traditional 5x5 kernel and introduces `nn.Hardswish` integrations targeting specific representation edges. Scales up middle stage (Stage3) to heavily absorb complexity on the tiny 4x4 representations.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ConvNeXt5x5Block(nn.Module):
    def __init__(self, dim: int, expansion: int = 3) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * expansion, 1, bias=False)
        self.act = nn.Hardswish(inplace=True)
        self.pw2 = nn.Conv2d(dim * expansion, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))

def ds_down(in_ch: int, out_ch: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.Conv2d(in_ch, out_ch, 1, bias=False),
        nn.BatchNorm2d(out_ch)
    )

class ConvNeXt5x5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True)
        )
        
        self.stage1 = nn.Sequential(*[ConvNeXt5x5Block(32) for _ in range(2)])
        self.down1 = ds_down(32, 64)
        
        self.stage2 = nn.Sequential(*[ConvNeXt5x5Block(64) for _ in range(2)])
        self.down2 = ds_down(64, 128)
        
        self.stage3 = nn.Sequential(*[ConvNeXt5x5Block(128) for _ in range(4)])
        self.down3 = ds_down(128, 256)
        
        self.stage4 = nn.Sequential(*[ConvNeXt5x5Block(256) for _ in range(1)])
        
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
    return ConvNeXt5x5()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)