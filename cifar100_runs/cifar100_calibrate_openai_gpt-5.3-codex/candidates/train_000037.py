"""
Accuracy-oriented trimmed dual-mixer fusion model.

Inspiration:
- train_000033's high-accuracy two-mixer + fused-feature design.
- train_000025's strong low-res hybridization behavior.

Changes added here:
- Keeps two mixer blocks but with moderated hidden sizes for better CPU tradeoff.
- Uses bottleneck refine before tokenization for stronger 4x4 features.
- Adds a compact projection head after feature concatenation to stabilize fusion quality.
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


class TrimmedAccuracyMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 124
        self.stem = nn.Sequential(
            cbr(3, 44, 1),
            cbr(44, 76, 2),
            cbr(76, 108, 2),
            cbr(108, dim, 2),
        )
        self.refine = BottleneckRefine(channels=dim, hidden=100)

        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=28, channel_hidden=224),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=28, channel_hidden=224),
        )
        self.norm = nn.LayerNorm(dim)

        self.proj = nn.Sequential(
            nn.Linear(dim * 2, 160),
            nn.GELU(),
        )
        self.head = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))
        tok = x.flatten(2).transpose(1, 2)
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        fused = torch.cat([conv_feat, tok_feat], dim=1)
        fused = self.proj(fused)
        return self.head(fused)


def build_model() -> nn.Module:
    return TrimmedAccuracyMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.09)