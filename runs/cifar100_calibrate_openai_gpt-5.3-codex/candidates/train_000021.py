"""
Compact 4x4-token Mixer-CNN hybrid aimed at improving the accuracy/latency tradeoff.

Inspiration:
- Parent train_000020's strong tiny MLP-Mixer head at 4x4 tokens.
- Parent train_000019's lesson that low-resolution refinement is cheap and useful.

Changes added here:
- Adds a lightweight residual 3x3 refinement on the 4x4 feature map before token mixing.
- Uses two compact mixer blocks with bottlenecked token mixing (16 -> 24 -> 16) to increase
  global interaction capacity at limited cost.
- Keeps a moderate embedding width to avoid large latency regressions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ResidualRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)   # [B, C, T]
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class CompactRefinedMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 36, 1),      # 32x32
            cbr(36, 60, 2),     # 16x16
            cbr(60, 84, 2),     # 8x8
            cbr(84, dim, 2),    # 4x4
        )
        self.refine = ResidualRefine(dim)
        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192),
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = x.flatten(2).transpose(1, 2)   # [B, 16, C]
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return CompactRefinedMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)