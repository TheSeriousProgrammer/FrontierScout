"""
CSP-style low-resolution refinement CNN for balanced accuracy/latency.

Inspiration:
- Parent train_000012's low-resolution residual learning.
- CPU lesson that dense conv is generally friendlier than depthwise-heavy micro-ops.

Changes added here:
- Applies split-transform-merge refinement only at 4x4 to increase expressivity cheaply.
- Uses partial-channel processing (CSP-like) to reduce compute versus full-width dual-conv refinement.
- Retains a simple global average pooled classifier for optimization stability.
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
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(self.right, self.right, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.right)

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
        out = torch.cat([xa, xb], dim=1)
        return self.fuse(out)


class CSPRefineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 32, 1),      # 32x32
            cbr(32, 64, 2),     # 16x16
            cbr(64, 96, 2),     # 8x8
            cbr(96, 128, 2),    # 4x4
        )
        self.refine = CSPRefine(128)
        self.tail = cbr(128, 144, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(144, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return CSPRefineCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)