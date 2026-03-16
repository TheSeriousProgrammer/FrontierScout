"""
Candidate 26: train_000021 + Squeeze-and-Excitation at Residual Blocks

Inspiration: train_000021 (0.349 acc, 0.137ms) is the accuracy champion with
double pre-activation residual blocks at 2x2 spatial. SE attention was tried
in Gen 1 (train_000009) on a weak backbone with no benefit, but at 2x2 spatial
resolution SE is essentially free (global avg pool over 4 pixels, tiny FC).

Changes from train_000021:
- Added SE attention (reduction=16, so 320→20→320) after each residual conv
- Wider FC head: 320→320→100 (matching feature dim)
- Same backbone: 40→80→160→320 with MaxPool, 2 pre-act residual blocks at 2x2
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class SEResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential downsampling
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Pre-activation residual block 5 with SE: 320→320 at 2x2 spatial
        self.res5_bn = nn.BatchNorm2d(320)
        self.res5_act = nn.GELU()
        self.res5_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)
        self.res5_se = SEBlock(320, reduction=16)

        # Pre-activation residual block 6 with SE: 320→320 at 2x2 spatial
        self.res6_bn = nn.BatchNorm2d(320)
        self.res6_act = nn.GELU()
        self.res6_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)
        self.res6_se = SEBlock(320, reduction=16)

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(320)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 320, bias=False),
            nn.BatchNorm1d(320),
            nn.GELU(),
            nn.Linear(320, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-activation residual block 5 with SE
        identity = x
        x = self.res5_bn(x)
        x = self.res5_act(x)
        x = self.res5_conv(x)
        x = self.res5_se(x)
        x = x + identity

        # Pre-activation residual block 6 with SE
        identity = x
        x = self.res6_bn(x)
        x = self.res6_act(x)
        x = self.res6_conv(x)
        x = self.res6_se(x)
        x = x + identity

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return SEResidualClassifier()


loss_fn = nn.CrossEntropyLoss()