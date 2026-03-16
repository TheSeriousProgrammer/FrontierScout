"""
Current architecture: Widened version of train_000004's ConvClassifier.
Inspirations: EfficientNet balanced scaling (Tan & Le, 2019), focusing on width for capacity.
Changes: Increased channels (32->40, 64->80, 160->200), expecting accuracy gain >0.20 with cpu_inference_ms <0.07ms.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(40, 80, kernel_size=3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(80, 200, kernel_size=3, padding=1),
            nn.BatchNorm2d(200),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(200, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()