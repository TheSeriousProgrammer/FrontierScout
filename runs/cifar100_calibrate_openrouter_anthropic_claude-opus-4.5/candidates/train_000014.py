"""
Architecture: Deeper CNN with LeakyReLU

Inspiration: train_000006 achieved the best accuracy (26.49%) with 5 conv layers.
This candidate uses the same architecture but replaces ReLU with LeakyReLU to
improve gradient flow, especially for dying neurons in deeper networks.

Changes from train_000006:
- Replaced all ReLU activations with LeakyReLU(0.1)
- Kept same 5-block deeper structure with BatchNorm
- LeakyReLU prevents dead neurons and may help with training stability
- Target: Improve upon train_000006's 26.49% accuracy

Hypothesis: LeakyReLU's non-zero gradient for negative inputs may help the
deeper network train better, particularly with limited training epochs.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeeperLeakyReLUCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 4x4 (no pooling, more features)
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.LeakyReLU(0.1),
            # Block 5: 4x4 -> 1x1 via adaptive pooling
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return DeeperLeakyReLUCNN()


loss_fn = nn.CrossEntropyLoss()