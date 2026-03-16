"""
Plain strided CNN with a lightweight 1x1 channel-mixing head at low resolution.

Inspiration:
- Parent train_000007's efficient strided conv backbone.
- Network-in-Network / modern pointwise channel mixing applied after spatial
  reduction to improve expressiveness at low cost.

Changes added here:
- Keeps only standard dense convolutions (CPU-friendly kernels).
- Adds 1x1 -> 3x3 -> 1x1 low-resolution head before global pooling.
- Targets better feature disentanglement with limited latency impact.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr3(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def cbr1(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class PointwiseHeadCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            cbr3(3, 32, 1),      # 32x32
            cbr3(32, 64, 2),     # 16x16
            cbr3(64, 96, 2),     # 8x8
            cbr3(96, 128, 2),    # 4x4
        )
        self.head_conv = nn.Sequential(
            cbr1(128, 160),
            cbr3(160, 160, 1),
            cbr1(160, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.head_conv(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return PointwiseHeadCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)