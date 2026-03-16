"""
Balanced CSP-refined single-mixer dual-head hybrid.

Inspiration:
- train_000032's excellent single-mixer latency/accuracy behavior.
- train_000025's dual-head complementarity.
- CSP-style partial processing to reduce compute at fixed width.

Changes added here:
- Adds a lightweight CSP refine block at 4x4 to improve local detail with controlled cost.
- Uses one compact mixer block for global token interaction.
- Combines token and conv logits via averaging for robust complementary supervision.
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
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        c1 = channels // 2
        c2 = channels - c1
        self.c1 = c1
        self.c2 = c2

        self.proc = nn.Sequential(
            nn.Conv2d(c2, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xa, xb = torch.split(x, [self.c1, self.c2], dim=1)
        yb = self.act(xb + self.proc(xb))
        y = torch.cat([xa, yb], dim=1)
        return self.fuse(y)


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
        t = self.norm1(x).transpose(1, 2)
        t = self.token_mlp(t).transpose(1, 2)
        x = x + t
        x = x + self.channel_mlp(self.norm2(x))
        return x


class CSPDualHeadMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 112
        self.stem = nn.Sequential(
            cbr(3, 40, 1),
            cbr(40, 64, 2),
            cbr(64, 92, 2),
            cbr(92, dim, 2),
        )
        self.refine = CSPRefine(channels=dim, hidden=72)

        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=208)
        self.norm = nn.LayerNorm(dim)

        self.head_conv = nn.Linear(dim, 100)
        self.head_tok = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))
        logits_conv = self.head_conv(conv_feat)

        tok = x.flatten(2).transpose(1, 2)
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)
        logits_tok = self.head_tok(tok_feat)

        return 0.5 * (logits_conv + logits_tok)


def build_model() -> nn.Module:
    return CSPDualHeadMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)