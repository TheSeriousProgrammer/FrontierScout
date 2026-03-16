"""
Current architecture: Builds on train_000004's ConvClassifier with BatchNorm after convs before ReLU.
Inspirations: MobileNet pokarmV1 depthwise separable for efficiency (Howard et al., 2017), EfficientNet scaling for balanced performance.
Changes: Replaced standard convs with depthwise separable (depthwise + pointwise), hoping for reduced ops to lower inference time <0.06ms while accuracy >0.18.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
 curricular            nn.Conv2d(3, 3, kernel_size=3, groups=3, padding=1),  # Depthwise
            nn.Conv2d(3, 32, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, groups=32, padding=1),  # Depthwise
            nn.Conv2d(32, 64, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, groups=64, padding=1),  # Depthwise
            nn.Conv2d(64, 160, kernel_size=1),  # Pointwise
            nn.BatchNorm2d(160),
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