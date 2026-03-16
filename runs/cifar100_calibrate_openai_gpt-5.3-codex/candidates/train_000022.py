"""
CSP-refine CNN with a single lightweight 4x4 token-mixing block.

Inspiration:
- Parent train_000019's CSP-style low-resolution refinement for efficient conv expressivity.
- Parent train_000020's finding that attention-free global token mixing is effective at 4x4.

Changes added here:
- Keeps the CPU-friendly strided conv + CSP refine backbone.
- Projects to a slightly narrower token dimension and applies one bottlenecked mixer block
  for cheap global context.
- Uses token-mean pooled representation for a stable single-head classifier.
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


class CSPRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.left = channels // 2
        self.right = channels - self.left

        self.conv1 = nn.Conv2d(self.right, self.right, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.right)
        self.conv2 = nn.Conv2d(self.right, self.right, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.right)
        self.act = nn.ReLU(inplace=True)

        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xa, xb = x[:, : self.left], x[:, self.left :]
        yb = self.act(self.bn1(self.conv1(xb)))
        yb = self.bn2(self.conv2(yb))
        xb = self.act(xb + yb)
        return self.fuse(torch.cat([xa, xb], dim=1))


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


class CSPMixerHybrid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 32, 1),      # 32x32
            cbr(32, 64, 2),     # 16x16
            cbr(64, 96, 2),     # 8x8
            cbr(96, 128, 2),    # 4x4
        )
        self.refine = CSPRefine(128)
        self.proj = nn.Sequential(
            nn.Conv2d(128, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.mixer = MixerBlock(dim=96, num_tokens=16, token_hidden=20, channel_hidden=176)
        self.norm = nn.LayerNorm(96)
        self.head = nn.Linear(96, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)   # [B, 16, 96]
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return CSPMixerHybrid()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)