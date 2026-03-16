"""
Balanced conv-mixer hybrid with CSP-like low-resolution refinement.

Inspiration:
- Parent train_000021's efficient 4x4 token mixing.
- Parent train_000023's strong low-resolution residual refinement.
- Recent generation lessons favoring simple single-mixer hybrids over heavy fusion.

Changes added here:
- Introduces a CSP-style partial refinement at 4x4 to improve feature diversity cheaply.
- Uses a single compact Mixer block on 16 tokens for global context.
- Fuses token and pooled-conv features additively before one classifier head to keep latency controlled.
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
        left = channels // 2
        right = channels - left
        hidden = max(16, right - 8)

        self.left = nn.Identity()
        self.right = nn.Sequential(
            nn.Conv2d(right, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, right, 1, bias=False),
            nn.BatchNorm2d(right),
        )
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [x.shape[1] // 2, x.shape[1] - x.shape[1] // 2], dim=1)
        y2 = x2 + self.right(x2)
        y = torch.cat([self.left(x1), y2], dim=1)
        return self.out(y)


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


class BalancedCSPMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 120
        self.stem = nn.Sequential(
            cbr(3, 40, 1),
            cbr(40, 72, 2),
            cbr(72, 104, 2),
            cbr(104, dim, 2),
        )
        self.refine = CSPRefine(dim)
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=216)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))  # [B, C]

        tok = x.flatten(2).transpose(1, 2)  # [B, 16, C]
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        feat = conv_feat + tok_feat
        return self.head(feat)


def build_model() -> nn.Module:
    return BalancedCSPMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)