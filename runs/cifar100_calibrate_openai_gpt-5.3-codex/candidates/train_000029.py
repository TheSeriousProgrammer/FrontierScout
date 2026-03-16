"""
Accuracy-oriented dual-logit Refined Mixer CNN (leaner than heavy dual-head variants).

Inspiration:
- train_000021's strong residual refine + two-block mixer recipe.
- train_000025's dual-branch prediction fusion for accuracy gains.

Changes added here:
- Uses a moderately wider backbone and two compact mixer blocks for stronger token interaction.
- Produces conv-pooled and token-mixed logits with a learned scalar blend (very small fusion overhead).
- Keeps dense conv kernels and low token count (4x4) to remain CPU-conscious while pushing accuracy.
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


class DualLogitRefinedMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 112
        self.stem = nn.Sequential(
            cbr(3, 36, 1),
            cbr(36, 68, 2),
            cbr(68, 100, 2),
            cbr(100, 144, 2),
        )
        self.refine = ResidualRefine(144)
        self.proj = nn.Sequential(
            nn.Conv2d(144, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=28, channel_hidden=224),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=28, channel_hidden=224),
        )
        self.norm = nn.LayerNorm(dim)

        self.conv_head = nn.Linear(dim, 100)
        self.token_head = nn.Linear(dim, 100)
        self.mix_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.refine(self.stem(x)))                # [B,112,4,4]
        conv_feat = x.mean(dim=(2, 3))
        conv_logits = self.conv_head(conv_feat)

        t = x.flatten(2).transpose(1, 2)                        # [B,16,112]
        t = self.mixer(t)
        t_feat = self.norm(t).mean(dim=1)
        token_logits = self.token_head(t_feat)

        a = torch.sigmoid(self.mix_logit)
        return (1.0 - a) * conv_logits + a * token_logits


def build_model() -> nn.Module:
    return DualLogitRefinedMixer()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.085)