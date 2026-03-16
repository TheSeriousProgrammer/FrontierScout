"""
Ultra-lightweight architecture with Efficient Channel Attention (ECA).

This architecture targets beating the seed (train_000006) in BOTH metrics:
- 4 DW blocks (same as train_000006)
- Slightly larger channels: 20→40→60→80
- ECA attention (1D conv) instead of SE (more efficient)
- Target: >13% accuracy at <0.05ms

Target: Beat seed (12.22% acc, 0.05ms) and train_000006 (12.92%, 0.034ms).

Inspirations:
- train_000006's proven ultra-lightweight design (12.92%, 0.034ms)
- ECA-Net: Efficient Channel Attention with 1D convolution (no FC layers)
- Memory H1: 4 blocks + minimal changes for sub-0.05ms target

Changes from parent train_000006:
- Slightly increased channels (16→32→64 → 20→40→60→80)
- Added ECA in final block (lighter than SE)
- Used SiLU activation (smoother gradients than ReLU)
- Removed residual in stride blocks for speed
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EfficientChannelAttention(nn.Module):
    """ECA: Uses 1D convolution instead of FC layers for efficiency."""
    def __init__(self, channels: int, k_size: int = 3) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global average pooling: [B, C, H, W] -> [B, C, 1, 1]
        y = self.pool(x)
        # Reshape for 1D conv: [B, C, 1, 1] -> [B, 1, C]
        y = y.squeeze(-1).transpose(-1, -2)
        # Apply 1D conv: [B, 1, C] -> [B, 1, C]
        y = self.conv(y)
        # Reshape back: [B, 1, C] -> [B, C, 1, 1]
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y


class DWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_eca: bool = False) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.eca = EfficientChannelAttention(out_ch) if use_eca else None
        
        if not self.use_residual and in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act(self.bn1(self.dw(x)))
        out = self.bn2(self.pw(out))
        
        if self.eca is not None:
            out = self.eca(out)
        
        if self.use_residual:
            out = out + identity
        elif self.shortcut is not None:
            out = out + self.shortcut(identity)
        
        return self.act(out)


class UltraLightECANet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 20, 3, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.SiLU(inplace=True),
        )
        
        self.block1 = DWBlock(20, 40, stride=2, use_eca=False)
        self.block2 = DWBlock(40, 60, stride=1, use_eca=False)
        self.block3 = DWBlock(60, 80, stride=2, use_eca=False)
        self.block4 = DWBlock(80, 80, stride=1, use_eca=True)
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(80, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.head(x)


def build_model() -> nn.Module:
    return UltraLightECANet()


loss_fn = nn.CrossEntropyLoss()