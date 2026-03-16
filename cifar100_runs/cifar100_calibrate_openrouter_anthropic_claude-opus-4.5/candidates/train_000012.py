"""
Architecture: CNN with Optimized Channel Progression

Inspiration: train_000001 achieved 25.93% with channels 32→64→128→256.
This candidate explores a more gradual channel scaling that may be more
parameter-efficient while maintaining representational capacity.

Changes from train_000001:
- Changed channel progression: 32→64→128→256 → 32→64→96→160
- Kept same 4-block structure with BatchNorm
- Fewer parameters in later layers (which are more expensive)
- Target: Similar or better accuracy with faster inference

Hypothesis: Later layers at smaller spatial resolution don't need as many
channels; a gentler progression might maintain accuracy while being faster.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class OptimizedChannelCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 1x1
            nn.Conv2d(96, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return OptimizedChannelCNN()


loss_fn = nn.CrossEntropyLoss()