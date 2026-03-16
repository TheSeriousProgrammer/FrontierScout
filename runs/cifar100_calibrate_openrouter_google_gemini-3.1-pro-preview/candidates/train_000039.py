"""
Candidate 39: Deep 4x4 Phase (Depth vs Width Integration)
Inspiration: Trading extreme multi-channel broadswords (256/384 channels) for extended and repetitively deeper non-linear passes right on the zero limit border of the 4x4 stage latency discounting phenomena. 
Changes: Exceedingly shallow low-level feature stem mapping straight onto 192 channels. Traverses 5 consecutive blocks representing deep iterative spatial mappings before terminal dense conversion.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, kernel_size: int = 5, use_gelu: bool = False) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        hid = dim * expansion
        self.pw1 = nn.Conv2d(dim, hid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hid)
        self.act = nn.GELU() if use_gelu else nn.ReLU(inplace=True)
        self.pw2 = nn.Conv2d(hid, dim, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dw(x)
        x = self.bn1(x)
        x = self.pw1(x)
        x = self.bn2(x)
        x = self.act(x)
        x = self.pw2(x)
        x = self.bn3(x)
        return x + res

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = ConvNeXtBlock(32, expansion=2, kernel_size=5, use_gelu=False)
        
        self.down = nn.Sequential(
            nn.Conv2d(32, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True)
        )
        
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(192, expansion=2, kernel_size=5, use_gelu=False),
            ConvNeXtBlock(192, expansion=2, kernel_size=5, use_gelu=False),
            ConvNeXtBlock(192, expansion=2, kernel_size=5, use_gelu=False),
            ConvNeXtBlock(192, expansion=2, kernel_size=5, use_gelu=False),
            ConvNeXtBlock(192, expansion=4, kernel_size=5, use_gelu=True)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(192, 100)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down(x)
        x = self.stage2(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)