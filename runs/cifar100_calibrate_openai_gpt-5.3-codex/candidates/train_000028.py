"""
Fast compact Refine+Mixer model targeting low CPU latency.

Inspiration:
- train_000015's lesson that lean dense-conv pyramids are efficient.
- train_000022's finding that even one tiny 4x4 mixer can add useful global context.

Changes added here:
- Uses a narrower backbone than the strongest hybrids to keep inference fast.
- Adds one lightweight residual refine block at 4x4.
- Projects to a small embedding and applies a single tiny mixer block for minimal overhead.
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
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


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


class FastRefineTinyMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 72
        self.stem = nn.Sequential(
            cbr(3, 28, 1),
            cbr(28, 52, 2),
            cbr(52, 76, 2),
            cbr(76, 104, 2),
        )
        self.refine = ResidualRefine(104)
        self.proj = nn.Sequential(
            nn.Conv2d(104, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=16, channel_hidden=128)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.refine(self.stem(x)))
        x = x.flatten(2).transpose(1, 2)  # [B, 16, 72]
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return FastRefineTinyMixer()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)