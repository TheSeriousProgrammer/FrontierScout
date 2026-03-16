"""
Inspired by VGG-like architectures (Simonyan & Zisserman, 2015), stacking conv layers before pooling for deeper feature hierarchies.
Base changes from parent: Added two more conv64 layers after second relu and before pooling, removing last pooling to balance,
hoping for accuracy >0.12 at cost of slightly higher <0.07ms time from extra depth.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),  # Extra conv
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),  # Extra conv
            nn.ReLU(),
            nn.MaxPool2d(2),  # Removed last conv's pooling adjustment
            nn.Conv2d(64, 160, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()