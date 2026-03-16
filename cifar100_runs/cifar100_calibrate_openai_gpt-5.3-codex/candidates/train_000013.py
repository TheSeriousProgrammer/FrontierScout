"""
Conv stem + tiny transformer mixer at 4x4 tokens (16 tokens total).

Inspiration:
- Parent train_000008 hybrid idea for global token mixing.
- Keep attention cost low by tokenizing at 4x4 instead of 8x8.

Changes added here:
- Uses three strided conv stages before attention to reduce sequence length.
- Applies one compact encoder block on 16 tokens for global context.
- Preserves a simple mean-pooled token head for stable optimization.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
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


class LowTokenHybrid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.Conv2d(40, 64, kernel_size=3, stride=2, padding=1, bias=False),   # 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, dim, kernel_size=3, stride=2, padding=1, bias=False),  # 8x8
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, bias=False),  # 4x4
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.block = TinyEncoderBlock(dim=dim, heads=4, mlp_ratio=2)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                   # [B, 96, 4, 4]
        x = x.flatten(2).transpose(1, 2)   # [B, 16, 96]
        x = self.block(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return LowTokenHybrid()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)