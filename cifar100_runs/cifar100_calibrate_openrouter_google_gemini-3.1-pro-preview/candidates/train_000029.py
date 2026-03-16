"""
Candidate 29: Spatial Downsampling via Pure Depthwise Blocks
Inspiration: Standard 3x3 stride=2 convolutions used for downsampling between stages incur relatively high FLOP costs. Hypothesis 4 suggests pushing strict depthwise processing as heavily as possible.
Changes: Modifies the downsampling layers from `Conv2d(k=3, s=2)` to a sequential `Depthwise(k=7, s=2) -> Pointwise(k=1)` structure. Combined with aggressive stem skipping, this strives to replace almost all spatial multi-channel combinatorics in intermediate network with exclusively grouped depthwise mechanics.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        hid = dim * expansion
        self.pw1 = nn.Conv2d(dim, hid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hid)
        self.act = nn.ReLU(inplace=True)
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
        # Initial standard convolution to encode distinct channels immediately from RGB
        self.stem1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        
        # Pure depthwise downsamples starting at 16x16 -> 8x8
        self.stem2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=7, stride=2, padding=3, groups=16, bias=False),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = ConvNeXtBlock(32, expansion=2)
        
        # Pure depthwise downsamples from 8x8 -> 4x4
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=7, stride=2, padding=3, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(128, expansion=2),
            ConvNeXtBlock(128, expansion=2),
            ConvNeXtBlock(128, expansion=2)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(128, 100)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem1(x)
        x = self.stem2(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)