"""
Candidate 16: ConvNeXt-Micro 5x5 (Extreme Asymmetry)
Inspiration: Placing the bulk of computation at the lowest spatial resolution (4x4) where CPU operations are heavily discounted.
Changes: Combines the ConvNeXt block from Candidate 9 with a heavily asymmetric macro-architecture (1 block at 16x16, 1 block at 8x8, 3 blocks at 4x4) and wide channel expansion at the deep layer to maximize accuracy under 0.05ms. Uses strictly in-place ReLUs and no final activation on residuals.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtMicroBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        hid = dim * expansion
        self.pw1 = nn.Conv2d(dim, hid, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hid)
        self.act = nn.ReLU(inplace=True)
        self.pw2 = nn.Conv2d(hid, dim, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dwconv(x)
        x = self.bn1(x)
        x = self.pw1(x)
        x = self.bn2(x)
        x = self.act(x)
        x = self.pw2(x)
        x = self.bn3(x)
        return x + res

class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.stage1 = ConvNeXtMicroBlock(32)
        self.down1 = Downsample(32, 64)
        self.stage2 = ConvNeXtMicroBlock(64)
        self.down2 = Downsample(64, 192)
        self.stage3 = nn.Sequential(
            ConvNeXtMicroBlock(192, expansion=2),
            ConvNeXtMicroBlock(192, expansion=2),
            ConvNeXtMicroBlock(192, expansion=2)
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
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)