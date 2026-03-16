"""
Candidate 3: Deeper VGG-style CNN with BatchNorm + Dropout

Inspiration: VGG-style architectures with BatchNorm are proven effective on
CIFAR-100. This uses a deeper architecture with progressive channel widening
and aggressive regularization.

Changes from parent:
- 7 conv layers instead of 3, with BatchNorm after each
- Progressive channels: 64->64->128->128->256->256->256
- Dropout between classifier layers
- Label smoothing in loss function for better generalization on 100 classes
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _make_block(in_c: int, out_c: int, num_convs: int) -> nn.Sequential:
    layers = []
    for i in range(num_convs):
        c_in = in_c if i == 0 else out_c
        layers.extend([
            nn.Conv2d(c_in, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ])
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class VGGStyleNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _make_block(3, 64, 2),      # 32->16
            _make_block(64, 128, 2),    # 16->8
            _make_block(128, 256, 3),   # 8->4
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model() -> nn.Module:
    return VGGStyleNet()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)