"""
Candidate 12: GELU activations + Dirac-style init + FC Head

Inspiration: The "94% on CIFAR-10 in 3.29s" paper (arXiv 2404.00498) uses
GELU activations and Dirac (identity) initialization for conv layers to
dramatically speed up convergence. These techniques are specifically designed
for fast training and should help in our short training budget.

Using train_000006's proven wider architecture (48→96→192→384) but replacing
ReLU with GELU and adding Dirac initialization for conv layers after the first.

Changes from train_000006:
- GELU activations instead of ReLU (smoother gradients, better convergence)
- Dirac initialization for conv layers (identity-like init for faster convergence)
- Kept the proven wider channels + FC head structure
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GELUConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(384, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Dirac init for conv layers where possible
                if m.weight.size(1) <= m.weight.size(0):
                    try:
                        nn.init.dirac_(m.weight)
                    except Exception:
                        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return GELUConvClassifier()


loss_fn = nn.CrossEntropyLoss()