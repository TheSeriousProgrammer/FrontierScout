"""
Candidate 19: ConvNeXt Factorized
Inspiration: Using factorized 1D convolutions (1x5 + 5x1) to replace 2D large kernels (5x5) and lower CPU FLOP intensity.
Changes: Drops the 2D 5x5 depthwise filter for a sequential 5x1 and 1x5 depthwise pair. Reduces arithmetic operations from 25 per spatial pixel down to 10, permitting us to double the expansion ratio (expansion=4) to recover/exceed feature expressivity for roughly the same CPU footprint.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtFactorizedBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        # Factorized spatial depthwise
        self.dw_y = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim, bias=False)
        self.dw_x = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        
        hid = dim * expansion
        self.pw1 = nn.Conv2d(dim, hid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hid)
        self.act = nn.ReLU(inplace=True)
        
        self.pw2 = nn.Conv2d(hid, dim, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dw_y(x)
        x = self.dw_x(x)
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
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        def down(in_c: int, out_c: int) -> nn.Module:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )
            
        self.stage1 = ConvNeXtFactorizedBlock(32, expansion=2)
        self.down1 = down(32, 64)
        self.stage2 = ConvNeXtFactorizedBlock(64, expansion=4)
        self.down2 = down(64, 128)
        self.stage3 = nn.Sequential(
            ConvNeXtFactorizedBlock(128, expansion=4),
            ConvNeXtFactorizedBlock(128, expansion=4)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(128, 100)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)