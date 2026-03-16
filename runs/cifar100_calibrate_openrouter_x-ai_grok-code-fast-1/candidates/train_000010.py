"""
Current architecture: Swapped activation in train_000004's model.
Inspirations: EfficientNet's Swish (Ramachandran et al., 2017), for smoother training.
Changes: Used Swish instead of ReLU, anticipating better generalization for accuracy >0.19.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.swish = nn.SiLU()  # Swish activation
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()