"""
Fast-mid compact CNN with learned token-weighted pooling head.

Inspiration:
- train_000015/train_000032 style efficient strided conv backbones.
- Hybrid lessons that low-res token structure helps, but full mixer can cost latency.

Changes added here:
- Keeps a very compact 4-stage conv pyramid with one cheap residual refine.
- Replaces explicit token-mixer MLP with lightweight learned token weighting over 4x4 tokens.
- Fuses plain global average and token-weighted summary for low-overhead context diversity.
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


class FastTokenPoolCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 88
        self.stem = nn.Sequential(
            cbr(3, 28, 1),
            cbr(28, 48, 2),
            cbr(48, 72, 2),
            cbr(72, dim, 2),
        )
        self.refine = ResidualRefine(dim)

        self.token_logits = nn.Parameter(torch.zeros(16))
        self.head = nn.Linear(dim * 2, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))  # [B, C]

        tok = x.flatten(2).transpose(1, 2)  # [B, 16, C]
        w = torch.softmax(self.token_logits, dim=0)  # [16]
        tok_feat = (tok * w.view(1, 16, 1)).sum(dim=1)

        fused = torch.cat([conv_feat, tok_feat], dim=1)
        return self.head(fused)


def build_model() -> nn.Module:
    return FastTokenPoolCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)