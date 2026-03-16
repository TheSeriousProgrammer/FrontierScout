"""
Accuracy-oriented hybrid with complementary token-mixed and pooled-conv heads.

Inspiration:
- Parent train_000020's strong 4x4 MLP-style token mixing for global context.
- Parent train_000019's low-resolution refinement before classification.

Changes added here:
- Adds a low-cost residual refine at 4x4 before mixing.
- Uses two compact mixer blocks for richer global interactions.
- Combines token-mixed logits and pooled-conv logits by averaging to leverage complementary cues.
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
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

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


class DualHeadMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 112
        self.stem = nn.Sequential(
            cbr(3, 40, 1),      # 32x32
            cbr(40, 64, 2),     # 16x16
            cbr(64, 96, 2),     # 8x8
            cbr(96, dim, 2),    # 4x4
        )
        self.refine = ResidualRefine(dim)

        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=224),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=224),
        )
        self.norm = nn.LayerNorm(dim)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_token = nn.Linear(dim, 100)
        self.head_conv = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = self.pool(x).flatten(1)
        logits_conv = self.head_conv(conv_feat)

        tok = x.flatten(2).transpose(1, 2)   # [B, 16, C]
        tok = self.mixer(tok)
        tok = self.norm(tok).mean(dim=1)
        logits_tok = self.head_token(tok)

        return 0.5 * (logits_conv + logits_tok)


def build_model() -> nn.Module:
    return DualHeadMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)