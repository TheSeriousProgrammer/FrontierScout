"""
Candidate 8: Stride-2 convolutions replacing MaxPool + wider

Inspiration: train_000005 (Gen 0 winner, 26.9% acc, 0.065ms). Using
strided convolutions instead of MaxPool makes downsampling learnable,
which can extract better features. This is standard in modern architectures
(ResNets, etc.).

Changes from train_000005:
- Replaced MaxPool2d(2) with stride=2 in convolutions
- Slightly wider channels: 64→128→256→256
- Added a lightweight FC head with one hidden layer
- First conv stays stride=1 to preserve input information, followed
  by stride-2 convs for downsampling
"""
from __future__ import annotations

import torch
import torch.nn as nn


class StridedConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # 32x32 -> 32x32 (preserve input)
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 32x32 -> 16x16 (strided downsampling)
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 16x16 -> 8x8
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # 8x8 -> 4x4
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Global average pool
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 200, bias=False),
            nn.BatchNorm1d(200),
            nn.ReLU(inplace=True),
            nn.Linear(200, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return StridedConvClassifier()


loss_fn = nn.CrossEntropyLoss()