"""
Candidate 16: Fast 5-block CNN (train_000011 backbone + 5th block at 2x2)

Inspiration: train_000011 (0.293 acc, 0.064ms) is the fast Pareto point with
32→64→128→256 width and an FC head. train_000015 (0.310 acc, 0.119ms) showed
that adding a 5th conv block at 2x2 spatial resolution is nearly free
computationally but adds meaningful capacity.

Hypothesis: By adding a 5th block (256→256 at 2x2 spatial) to train_000011's
fast backbone, we can get close to train_000015's accuracy while keeping
inference close to train_000011's speed. The 5th block at 2x2 spatial does
only 256*256*3*3*2*2 = ~2.4M FLOPs, which is tiny.

Changes from train_000011:
- Added 5th conv block at 2x2 spatial (256→256, extremely cheap)
- Kept original width (32→64→128→256→256) for speed
- Added GELU activations (helped in train_000015)
- FC head: 256→192→100 (same as train_000011)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Fast5BlockClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 5: 2x2 -> global pool (extremely cheap)
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return Fast5BlockClassifier()


loss_fn = nn.CrossEntropyLoss()