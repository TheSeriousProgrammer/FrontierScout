"""
Candidate 26: Aggressive Skip + GELU fusion
Inspiration: Taking Hypothesis 1 from rolling lessons. By bypassing the 16x16 stage entirely using a double-strided stem, we can allocate more capacity to depth. This combines the aggressive stem from Candidate 24 with the selective GELU at the 4x4 resolution from Candidate 23.
Changes: Stem immediately creates an 8x8 feature map. Uses a standard ReLU ConvNeXt-style block for the 8x8 stage, and fully switches to GELU activations for the heavy 4x4 stage (4 blocks of 256 channels). Expects >27% accuracy under 0.05ms.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, use_gelu: bool = False) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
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
        # 32x32 -> 8x8 instantly
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 8x8 stage
        self.stage1 = ConvNeXtBlock(32, expansion=2, use_gelu=False)
        
        # 8x8 -> 4x4
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # 4x4 stage
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(256, expansion=2, use_gelu=True),
            ConvNeXtBlock(256, expansion=2, use_gelu=True),
            ConvNeXtBlock(256, expansion=2, use_gelu=True),
            ConvNeXtBlock(256, expansion=2, use_gelu=True)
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
        x = self.down1(x)
        x = self.stage2(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)