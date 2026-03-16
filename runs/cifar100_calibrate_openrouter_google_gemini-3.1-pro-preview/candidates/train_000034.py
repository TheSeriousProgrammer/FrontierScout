"""
Candidate 34: The 5-Microsecond Boundary
Inspiration: Seeking to frame out the absolute physical limit of model minimization on this CPU hardware. 
Changes: Couples a tiny 5x5 stride-4 starting layer directly with only two fully active residual blocks. Exactly one 8x8 layer (expansion=2) and precisely one 4x4 layer (expansion=4, GELU). Aims for incredibly high fractional accuracy-per-millisecond returns.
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
            nn.Conv2d(3, 32, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = ConvNeXtBlock(32, expansion=2, use_gelu=False)
        
        self.down = nn.Sequential(
            nn.Conv2d(32, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        
        self.stage2 = ConvNeXtBlock(96, expansion=4, use_gelu=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(96, 100)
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