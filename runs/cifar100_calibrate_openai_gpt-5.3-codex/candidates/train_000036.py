"""
Balanced conv-mixer hybrid with gated additive fusion.

Inspiration:
- train_000032's strong latency-efficient single-mixer backbone.
- train_000033's benefit from combining pooled-conv and token-mixed views.

Changes added here:
- Uses a bottleneck residual refinement at 4x4 for better low-res processing.
- Keeps only one compact mixer block to protect CPU latency.
- Replaces concat-heavy fusion with gated additive fusion to improve representation at lower overhead.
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


class GatedFusionMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 104
        self.stem = nn.Sequential(
            cbr(3, 36, 1),
            cbr(36, 64, 2),
            cbr(64, 88, 2),
            cbr(88, dim, 2),
        )
        self.refine = BottleneckRefine(dim, hidden=80)
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192)
        self.norm = nn.LayerNorm(dim)

        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))

        tok = x.flatten(2).transpose(1, 2)
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        g = self.gate(torch.cat([conv_feat, tok_feat], dim=1))
        fused = conv_feat + g * tok_feat
        return self.head(fused)


def build_model() -> nn.Module:
    return GatedFusionMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)