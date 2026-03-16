"""
Shallow strided Conv-BN-ReLU classifier for balanced accuracy/latency.

Inspiration:
- RepVGG-style plain stacks with stride-based downsampling.
- Efficient CIFAR pyramids that avoid very deep micro-block chains.

Changes vs parents:
- Much shallower than the strongest Rep-style parent to cut CPU time.
- Retains BatchNorm for optimization stability.
- Progressive stride-2 transitions to quickly reduce spatial cost.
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


class ShallowStrideCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            cbr(3, 32, 1),
            cbr(32, 64, 2),
            cbr(64, 96, 2),
            cbr(96, 128, 2),
            cbr(128, 128, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(128, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return ShallowStrideCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)