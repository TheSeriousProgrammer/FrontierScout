"""
Fast baseline-inspired CNN.

Inspiration:
- Parent model's plain Conv-ReLU pyramid (kept for CPU-friendly inference).
- Lightweight CIFAR-style classifiers that downsample early to reduce FLOPs.

Changes vs parent:
- Fewer channels and one extra downsampling stage to cut CPU cost.
- Kept architecture very simple (no normalization) for minimal inference overhead.
- Uses mild label smoothing to improve generalization without changing training loop assumptions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FastTinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(96, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return FastTinyCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)