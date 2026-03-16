"""
Architecture: 5-block CNN with classifier dropout (train_000030 + light regularization)

Inspiration: train_000030 (30.25%, 0.055ms) is the accuracy champion.
Previous experiments showed heavy dropout hurts, but light dropout at
classifier only might help generalization without disrupting training.

Changes from train_000030:
- Added Dropout(0.2) before final linear layer only
- Same channel pattern: 24→48→96→144→192
- Same 5-block structure with pool at every block
- Minimal change to test if light regularization helps

Hypothesis: Light dropout (0.2) only at the classifier level provides
regularization without the training instability of deeper dropout.
This might help CIFAR-100's 100-class classification.
Target: >30.5% accuracy under 0.056ms.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Regularized5BlockCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4: 4x4 -> 2x2
            nn.Conv2d(96, 144, kernel_size=3, padding=1),
            nn.BatchNorm2d(144),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 5: 2x2 -> 1x1
            nn.Conv2d(144, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model() -> nn.Module:
    return Regularized5BlockCNN()


loss_fn = nn.CrossEntropyLoss()