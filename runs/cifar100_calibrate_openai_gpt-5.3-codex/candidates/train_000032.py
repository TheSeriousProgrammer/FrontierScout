"""
Fast-mid compact hybrid CNN with one tiny mixer stage.

Inspiration:
- Parent train_000001's low-overhead conv pyramid for CPU speed.
- Parent train_000021's insight that one 4x4 mixing step can boost representation quality.

Changes added here:
- Keeps a narrower conv backbone for latency.
- Adds a lightweight residual refinement at 4x4.
- Uses one small Mixer block to inject global token interaction with minimal overhead.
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


class ResidualRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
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
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class FastTinyMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 32, 1),
            cbr(32, 56, 2),
            cbr(56, 80, 2),
            cbr(80, dim, 2),
        )
        self.refine = ResidualRefine(dim)
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=16, channel_hidden=160)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.fc(x)


def build_model() -> nn.Module:
    return FastTinyMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)