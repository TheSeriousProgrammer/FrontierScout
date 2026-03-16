"""
Candidate 27: Extreme Spatial Compression - 2x2 Stage
Inspiration: Taking Hypothesis 2. Bypassing 16x16 was highly effective. If we introduce one more downsample, pushing the final stage block out to a 2x2 grid, we can heavily increase the channel counts to extract deep dense features with effectively zero measurable CPU penalty due to microscopic spatial size.
Changes: Downsamples all the way to 2x2 resolution. 3 stages at 8x8 (32 channels), 4x4 (128 channels), and 2x2 (384 channels). Uses 7x7 depthwise kernels and GELU on the thick final stage mapping.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, use_gelu: bool = False) -> None:
        super().__init__()
        # For 2x2 resolution, a 7x7 depthwise operation acts fully encompassing.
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
        # 32x32 -> 16x16 -> 8x8
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # 8x8 stage
        self.stage1 = ConvNeXtBlock(32, expansion=2)
        
        # 8x8 -> 4x4
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        # 4x4 stage
        self.stage2 = ConvNeXtBlock(128, expansion=2)
        
        # 4x4 -> 2x2 (Final reduction step)
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True)
        )
        # 2x2 stage
        self.stage3 = nn.Sequential(
            ConvNeXtBlock(384, expansion=2, use_gelu=True),
            ConvNeXtBlock(384, expansion=2, use_gelu=True)
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(384, 100)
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