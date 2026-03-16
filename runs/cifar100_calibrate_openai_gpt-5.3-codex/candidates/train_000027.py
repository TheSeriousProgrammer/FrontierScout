"""
Two-block CSP-Mixer with richer token statistics.

Inspiration:
- train_000021's gain from stacking two compact mixer blocks.
- train_000022's efficient CSP-refine low-resolution backbone.

Changes added here:
- Uses two lightweight mixer blocks at 4x4 tokens for stronger global interaction.
- Aggregates token mean + token max (complementary summaries) and combines with conv pooled feature.
- Uses a compact fusion MLP head to improve representation quality with small latency overhead.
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


class CSPRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.left = channels // 2
        right = channels - self.left
        self.conv1 = nn.Conv2d(right, right, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(right)
        self.conv2 = nn.Conv2d(right, right, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(right)
        self.act = nn.ReLU(inplace=True)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xa, xb = x[:, : self.left], x[:, self.left :]
        y = self.act(self.bn1(self.conv1(xb)))
        y = self.bn2(self.conv2(y))
        xb = self.act(xb + y)
        return self.fuse(torch.cat([xa, xb], dim=1))


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.n2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.n1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.n2(x))
        return x


class TwoBlockCSPMixerStatFuse(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 32, 1),
            cbr(32, 64, 2),
            cbr(64, 96, 2),
            cbr(96, 128, 2),
        )
        self.refine = CSPRefine(128)
        self.proj = nn.Sequential(
            nn.Conv2d(128, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192),
        )
        self.norm = nn.LayerNorm(dim)

        self.fuse = nn.Sequential(
            nn.Linear(dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.refine(self.stem(x)))                 # [B, 96, 4, 4]
        conv_feat = x.mean(dim=(2, 3))                           # [B, 96]

        t = x.flatten(2).transpose(1, 2)                         # [B, 16, 96]
        t = self.mixer(t)
        t = self.norm(t)
        t_mean = t.mean(dim=1)
        t_max = t.max(dim=1).values

        z = torch.cat([conv_feat, t_mean, t_max], dim=1)         # [B, 288]
        return self.fuse(z)


def build_model() -> nn.Module:
    return TwoBlockCSPMixerStatFuse()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)