"""
Architecture: CNN with Wider Middle Layers

Inspiration: train_000001's 4-block structure is effective. This variant
increases capacity in middle layers where spatial resolution is moderate
(16x16 and 8x8), which may capture more discriminative features.

Changes from train_000001:
- Increased middle layer channels: 64→80, 128→160
- Kept first layer small (32) since it processes raw pixels
- Kept final layer at 256 for classification capacity
- Channel progression: 32→80→160→256 (vs 32→64→128→256)
- Target: Better accuracy with moderate inference increase

Hypothesis: Middle layers process the most semantically meaningful features;
giving them more capacity might improve accuracy more than scaling uniformly.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WiderMiddleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16 (keep small - raw pixels)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8 (wider - important features)
            nn.Conv2d(32, 80, kernel_size=3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4 (wider - semantic features)
            nn.Conv2d(80, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 1x1 (classification capacity)
            nn.Conv2d(160, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return WiderMiddleCNN()


loss_fn = nn.CrossEntropyLoss()