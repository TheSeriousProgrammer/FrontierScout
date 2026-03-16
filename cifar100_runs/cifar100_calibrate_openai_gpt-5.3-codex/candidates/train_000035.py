"""
Fast hybrid with low-resolution projection and tiny token mixer.

Inspiration:
- Parent train_000001's compact early-downsampling efficiency.
- Parent train_000021's low-token-count mixer at 4x4.
- Recent fast-mid candidates suggesting one tiny global-mixing step is often worthwhile.

Changes added here:
- Keeps a narrow conv stem for speed, then projects 4x4 features to a smaller mixer width.
- Applies one very small Mixer block at projected width to limit MLP cost.
- Uses direct token-mean head for minimal classifier overhead.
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


class ProjectedFastMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 28, 1),
            cbr(28, 48, 2),
            cbr(48, 72, 2),
            cbr(72, 88, 2),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(88, 72, 1, bias=False),
            nn.BatchNorm2d(72),
            nn.ReLU(inplace=True),
        )
        self.mixer = MixerBlock(dim=72, num_tokens=16, token_hidden=16, channel_hidden=128)
        self.norm = nn.LayerNorm(72)
        self.fc = nn.Linear(72, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ProjectedFastMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)