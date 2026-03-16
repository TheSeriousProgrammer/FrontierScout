"""
Accuracy-oriented conv-mixer model with lean dual-feature fusion.

Inspiration:
- Parent train_000021's two-block mixer capacity for richer token interaction.
- Parent train_000023's low-resolution bottleneck refinement.
- Recent strong hybrids showing complementary pooled-conv and token features.

Changes added here:
- Increases 4x4 embedding width moderately for representation power.
- Uses two compact mixer blocks for stronger global mixing.
- Concatenates pooled-conv and token-mean features into one classifier head (no dual-logit branch).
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
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class AccuracyFusionMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 128
        self.stem = nn.Sequential(
            cbr(3, 44, 1),
            cbr(44, 76, 2),
            cbr(76, 108, 2),
            cbr(108, dim, 2),
        )
        self.refine = BottleneckRefine(channels=dim, hidden=104)
        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=32, channel_hidden=256),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=32, channel_hidden=256),
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim * 2, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))
        tok = x.flatten(2).transpose(1, 2)
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        fused = torch.cat([conv_feat, tok_feat], dim=1)
        return self.head(fused)


def build_model() -> nn.Module:
    return AccuracyFusionMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)