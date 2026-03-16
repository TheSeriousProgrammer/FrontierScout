"""
Refined shallow strided Conv-BN-ReLU pyramid for CIFAR-100.

Inspiration:
- Parent train_000007's strong CPU-friendly plain-conv tradeoff.
- RepVGG-style dense 3x3 stacks with progressive stride-2 reduction.

Changes added here:
- Keeps the same simple operator family (Conv+BN+ReLU) for CPU stability.
- Reallocates channels to strengthen mid/late representation slightly.
- Adds one extra late 3x3 refinement at 4x4 where spatial cost is low, aiming
  to recover/beat the best parent accuracy with moderate latency increase.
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


class RefinedShallowCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            cbr(3, 32, 1),     # 32x32
            cbr(32, 64, 2),    # 16x16
            cbr(64, 104, 2),   # 8x8
            cbr(104, 136, 2),  # 4x4
            cbr(136, 160, 1),  # 4x4
            cbr(160, 160, 1),  # 4x4 refinement
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return RefinedShallowCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)