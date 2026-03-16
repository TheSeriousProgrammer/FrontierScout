"""
Candidate 30: The Asymmetric Expansion Strategy
Inspiration: Pushing the efficient frontier further. By dropping the stage depth slightly from Candidate 26 (from 4 blocks to 3 at 4x4 resolution) to save latency, but heavily increasing the pointwise expansion ratio (from 2 to 4) purely on the final block acting as a dense feature encoder before the pool and classifier.
Changes: Uses a double-stride stem skipping directly to 8x8. 1 standard ConvNeXt block at 8x8 (32 channels, exp 2). 3 ConvNeXt blocks at 4x4 (256 channels), where the first two are standard (exp 2, ReLU) and the very last is deeply expanded internally (exp 4, GELU) to feed an immensely rich spatial embedding matrix directly into the single head classifier.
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
        # Stem directly bounding to 8x8 maps instantly
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.stage1 = ConvNeXtBlock(32, expansion=2)
        
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # 3 stage 4x4 blocks -> Standard (Relu 2x), Standard (Relu 2x), Thick Dense Embedded (GELU 4x)
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(256, expansion=2),
            ConvNeXtBlock(256, expansion=2),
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
        x = self.down1(x)
        x = self.stage2(x)
        return self.head(x)

def build_model() -> nn.Module:
    return Model()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)