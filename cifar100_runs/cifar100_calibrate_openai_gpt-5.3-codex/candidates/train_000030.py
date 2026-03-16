"""
Cross-scale token-mixing CNN with 4x4 and 2x2 low-resolution branches.

Inspiration:
- train_000021/000022: efficient 4x4 token mixing after strided conv backbone.
- Multi-scale representation idea from hierarchical vision models, adapted in a very lightweight form.

Changes added here:
- Builds one mixer branch on 4x4 tokens (16 tokens) and a second tiny mixer branch on pooled 2x2 tokens.
- Fuses both token summaries with conv pooled features to improve global context coverage.
- Keeps operations dense and compact to preserve CPU efficiency.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class CrossScaleMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 32, 1),
            cbr(32, 64, 2),
            cbr(64, 96, 2),
            cbr(96, 128, 2),
        )
        self.refine = ResidualRefine(128)
        self.proj = nn.Sequential(
            nn.Conv2d(128, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        self.mixer_4x4 = MixerBlock(dim=dim, num_tokens=16, token_hidden=20, channel_hidden=176)
        self.mixer_2x2 = MixerBlock(dim=dim, num_tokens=4, token_hidden=8, channel_hidden=144)

        self.norm4 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.head = nn.Sequential(
            nn.Linear(dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.refine(self.stem(x)))                  # [B,96,4,4]
        conv_feat = x.mean(dim=(2, 3))                            # [B,96]

        t4 = x.flatten(2).transpose(1, 2)                         # [B,16,96]
        t4 = self.mixer_4x4(t4)
        f4 = self.norm4(t4).mean(dim=1)

        x2 = F.avg_pool2d(x, kernel_size=2, stride=2)             # [B,96,2,2]
        t2 = x2.flatten(2).transpose(1, 2)                        # [B,4,96]
        t2 = self.mixer_2x2(t2)
        f2 = self.norm2(t2).mean(dim=1)

        return self.head(torch.cat([conv_feat, f4, f2], dim=1))


def build_model() -> nn.Module:
    return CrossScaleMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)