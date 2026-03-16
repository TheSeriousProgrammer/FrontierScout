"""
Compact conv model with token-axis Conv1d mixer at 4x4 resolution.

Inspiration:
- train_000032's efficient low-res tokenization strategy.
- MLP-Mixer idea of token/channel decoupled mixing, adapted to conv1d token mixing for CPU-friendliness.

Changes added here:
- Introduces lightweight TokenConvMixer blocks operating on 16 tokens (4x4) using grouped 1D conv.
- Keeps backbone width moderate and uses one bottleneck refine block before mixing.
- Uses additive conv+token feature fusion to avoid large classifier input growth.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class BottleneckRefine(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TokenConvMixerBlock(nn.Module):
    def __init__(self, dim: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mix = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=4, bias=False),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1, bias=False),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]
        t = self.norm1(x).transpose(1, 2)   # [B, C, N]
        t = self.token_mix(t).transpose(1, 2)
        x = x + t
        x = x + self.channel_mlp(self.norm2(x))
        return x


class TokenConvHybridCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 32, 1),
            cbr(32, 56, 2),
            cbr(56, 80, 2),
            cbr(80, dim, 2),
        )
        self.refine = BottleneckRefine(channels=dim, hidden=72)

        self.mixer = nn.Sequential(
            TokenConvMixerBlock(dim=dim, channel_hidden=160),
            TokenConvMixerBlock(dim=dim, channel_hidden=160),
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))
        tok = x.flatten(2).transpose(1, 2)
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        fused = conv_feat + tok_feat
        return self.head(fused)


def build_model() -> nn.Module:
    return TokenConvHybridCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)