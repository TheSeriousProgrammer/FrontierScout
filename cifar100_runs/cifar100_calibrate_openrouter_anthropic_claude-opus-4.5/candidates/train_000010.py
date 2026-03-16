"""
Architecture: CNN with BatchNorm and improved classifier head

Inspiration: train_000001's conv backbone is solid, but the single linear
layer classifier might be a bottleneck for 100-class classification.

Changes from train_000001:
- Added a hidden layer (256->192->100) in the classifier with BatchNorm1d
- Light dropout (0.2) between hidden and output layer - not too aggressive
- Hypothesis: A richer classifier head helps map features to 100 classes
- Expected: Minimal inference overhead from small FC layers, better accuracy
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNRichHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model() -> nn.Module:
    return ConvBNRichHead()


loss_fn = nn.CrossEntropyLoss()