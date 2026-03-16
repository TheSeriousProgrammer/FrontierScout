"""
Candidate 32: One-Shot Aggressive Stem + Asymmetry
Inspiration: Generating identical spatial reductions into 8x8 instantly by using a single 7x7 stride=4 spatial convolution directly from RGB.
Changes: Collapses two early stem convolutions into one 7x7 stride-4 layer for immediate dimensionality reduction. Merges this headroom with a mildly deep 4x4 stage capped by our asymmetric expansion layer.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, use_gelu: bool = False) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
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
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = ConvNeXtBlock(32, expansion=2, use_gelu=False)
        
        self.down = nn.Sequential(
            nn.Conv2d(32, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(256, expansion=2, use_gelu=False),
            ConvNeXtBlock(256, expansion=2, use_gelu=False),
            ConvNeXtBlock(256, expansion=4, use_gelu=True)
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
        x = self.down(x)
        x = self.stage2(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)