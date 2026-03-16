"""
Architecture: CNN with BatchNorm + Label Smoothing Loss

Inspiration: train_000001's architecture was the best, but standard CrossEntropy
can lead to overconfident predictions. Label smoothing is a regularization 
technique that's especially effective for fine-grained classification like CIFAR-100.

Changes from train_000001:
- Exact same model architecture (proven to work well)
- Changed loss function to CrossEntropyLoss with label_smoothing=0.1
- Hypothesis: Label smoothing will improve generalization on 100 classes
- Expected: Same inference time, potentially better accuracy
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifierBN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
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
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifierBN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)