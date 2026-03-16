"""
Conv-stem + single transformer encoder hybrid.

Inspiration:
- Tiny patch-transformer parent for global token mixing.
- CNN stem priors to extract local edges/textures before attention.

Changes vs parents:
- Uses two strided conv stages before tokenization to reduce token count cost.
- Keeps only one transformer block for latency control.
- Uses mean token pooling head for simple classification.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y, _ = self.attn(y, y, y, need_weights=False)
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x


class ConvTransformerHybrid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 128
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )  # 32 -> 8
        self.block = TinyEncoderBlock(dim=dim, heads=4, mlp_ratio=2)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                  # [B, 128, 8, 8]
        x = x.flatten(2).transpose(1, 2)  # [B, 64, 128]
        x = self.block(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return ConvTransformerHybrid()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)