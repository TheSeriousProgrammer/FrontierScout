"""
Latency-oriented compact strided Conv-BN-ReLU classifier.

Inspiration:
- Fast shallow parent patterns that reduce resolution early.
- Keep dense-conv simplicity while trimming channel widths for speed.

Changes added here:
- Slightly narrower channel schedule than balanced models.
- Retains BN for trainability/accuracy stability.
- Uses only five conv stages and direct global average pooling head.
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


class CompactFastCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            cbr(3, 28, 1),      # 32x32
            cbr(28, 52, 2),     # 16x16
            cbr(52, 80, 2),     # 8x8
            cbr(80, 112, 2),    # 4x4
            cbr(112, 112, 1),   # 4x4
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(112, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return CompactFastCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)