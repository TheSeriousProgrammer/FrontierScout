"""
Current architecture: Hybrids train_000010's BN+SiLU with efficient separables and residuals.
Inspirations: MobileNet's depthwise separables for efficiency (Howard et al., 2017), residual connections for flow (He et al., 2016), Swish activation (Ramachandran et al., 2017).
Changes: Replace standard conv2/conv3 with dw+pw blocks, add shortcut for residuals, use adaptive avg pool for features, targeting acc >0.20 at ms <0.07 via capacity recovery without ms hike.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            # Separable block 1
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32),
            nn.Conv2d(32, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            # Separable block 2 with shortcut
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64),
            nn.Conv2d(64, 160, kernel_size=1),
            nn.BatchNorm2d(160),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )
        self.shortcut = nn.Conv2d(64, 160, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.net[0:6](x)  # Up to first sep block
        x2 = self.net[6:11](x1)  # Second sep block
        x2 += self.shortcut(x1.view(x1.size(0), x1.size(1), 1, 1).expand_as(x2))
        x = self.net[11:](x2)
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()