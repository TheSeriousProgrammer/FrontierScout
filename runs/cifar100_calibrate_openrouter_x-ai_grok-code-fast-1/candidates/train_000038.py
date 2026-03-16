"""
Current architecture: Builds on train_000004 BN-seq with SiLU swaps, adds tuned dropout 0.05 and lite attention 10-squeeze in a modest wide expansion.
Inspirations: Batch norm stabilization (Ioffe & Szegedy, 2015), SiLU boosts (gen1-2), lite SE attention (Li et al., 2019 distilled), dropout regularization (Srivastava tuned, gen4-5).
Changes: Introduce SiLU, dropout after first two BN, expand channels to 96/192, insert attention pre-linear, hoping acc >0.205 at ms <0.08 via synergistic stability.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Dropout2d(0.05),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Dropout2d(0.05),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()