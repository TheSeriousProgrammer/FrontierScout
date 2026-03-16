"""
Conv stem + tiny 4x4-token MLP-Mixer head (attention-free global mixing).

Inspiration:
- Parent train_000013 hybrid global-context approach at 16 tokens.
- Prior CPU lessons suggesting simpler dense linear ops may be preferable to attention overhead.

Changes added here:
- Replaces multi-head attention with one compact mixer block (token-mixing + channel-mixing MLPs).
- Keeps token count fixed at 16 via 4x4 conv downsampling stem.
- Uses a modest embedding width to target better latency/accuracy balance than attention-based hybrid.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, num_tokens),
            nn.GELU(),
            nn.Linear(num_tokens, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * 2
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)   # [B, C, T]
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class TinyMixerHybrid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 88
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
        self.mixer = MixerBlock(dim=dim, num_tokens=16)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                   # [B, 88, 4, 4]
        x = x.flatten(2).transpose(1, 2)   # [B, 16, 88]
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return TinyMixerHybrid()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)