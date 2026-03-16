"""
Candidate 14: Ultra-fast with tiny FC bottleneck head

Inspiration: train_000005 (0.269 acc, 0.065ms) is the speed champion.
The goal is to beat it on BOTH metrics - same or better accuracy with
same or better inference speed. This is the hardest target.

Strategy: Keep the EXACT same conv backbone as train_000005 (32→64→128→256)
but replace the direct 256→100 linear with a tiny bottleneck head.
The bottleneck (256→64→100) has fewer total params than 256→100 (25.6K)
vs (256*64 + 64*100 = 16.4K + 6.4K = 22.8K), so it's actually smaller!
But it adds a nonlinearity which may help discrimination.

Changes from train_000005:
- Replaced nn.Linear(256, 100) with bottleneck: 256→64→100 with BN1d+ReLU
- Total classifier params reduced from 25,700 to 22,964
- Extra nonlinearity may help 100-class discrimination
- Should have nearly identical or slightly better inference speed
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FastBottleneckClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FastBottleneckClassifier()


loss_fn = nn.CrossEntropyLoss()