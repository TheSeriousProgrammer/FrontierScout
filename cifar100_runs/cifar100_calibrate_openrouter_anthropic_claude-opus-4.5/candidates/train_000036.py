"""
Architecture: Enhanced 5-block CNN (26→52→104→156→208)

Inspiration: train_000030 achieved 30.25% accuracy at 0.055ms with 24→48→96→144→192.
This attempts to push accuracy higher by slightly increasing all channel counts
while maintaining the same uniform ~2x scaling pattern that proved optimal.

Changes from train_000030:
- Channels increased by ~8%: 26→52→104→156→208 (vs 24→48→96→144→192)
- Same 5-block structure with MaxPool at every block
- Maintains uniform scaling ratio
- Target: >31% accuracy, accepting slightly higher inference time (~0.062ms)

Hypothesis: The 5-block depth is proven optimal. A modest channel increase
might push accuracy past 30% without excessive inference cost.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Enhanced5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 26, kernel_size=3, padding=1),
            nn.BatchNorm2d(26),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(26, 52, kernel_size=3, padding=1),
            nn.BatchNorm2d(52),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(52, 104, kernel_size=3, padding=1),
            nn.BatchNorm2d(104),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(104, 156, kernel_size=3, padding=1),
            nn.BatchNorm2d(156),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(156, 208, kernel_size=3, padding=1),
            nn.BatchNorm2d(208),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(208, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return Enhanced5BlockCNN()


loss_fn = nn.CrossEntropyLoss()