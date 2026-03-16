"""
Compact patch-transformer classifier for architectural diversity.

Inspiration:
- ViT-style tokenization and self-attention.
- Practical tiny-transformer setups with conv patch embedding for images.

Changes vs parent:
- Introduces global token mixing via attention (non-convolutional bias).
- Uses small depth/width and pre-norm encoder blocks to remain lightweight.
- Keeps simple mean-pooled classification head.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyTransformerBlock(nn.Module):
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


class TinyPatchTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 128
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4, padding=0, bias=True)  # 32->8
        self.blocks = nn.Sequential(
            TinyTransformerBlock(dim=dim, heads=4, mlp_ratio=2),
            TinyTransformerBlock(dim=dim, heads=4, mlp_ratio=2),
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x)                 # [B, C, 8, 8]
        x = x.flatten(2).transpose(1, 2)  # [B, 64, C]
        x = self.blocks(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return TinyPatchTransformer()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)