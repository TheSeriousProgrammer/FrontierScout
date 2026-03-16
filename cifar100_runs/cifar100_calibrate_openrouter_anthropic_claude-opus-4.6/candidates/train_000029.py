"""
Candidate 29: train_000021 + Dual Pooling (AvgPool + MaxPool) + Label Smoothing

Inspiration: train_000021 (0.349 acc, 0.137ms) is the accuracy champion.
Global average pooling discards spatial max activations that could be
discriminative. Concatenating global avg pool and global max pool doubles
the feature vector (640 dims) with zero conv overhead, providing richer
representations. A slightly wider FC head handles the doubled features.
Label smoothing (0.05) may help generalization for 100 classes.

Changes from train_000021:
- Dual pooling: concat(AvgPool, MaxPool) → 640-dim feature vector
- FC head: 640→320→100 (wider first hidden to handle doubled input)
- Loss: CrossEntropyLoss with label_smoothing=0.05
- Same backbone and residual structure otherwise
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DualPoolResidualClassifier(nn.Module):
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

        # Pre-activation residual block 5: 320→320 at 2x2 spatial
        self.res5_bn = nn.BatchNorm2d(320)
        self.res5_act = nn.GELU()
        self.res5_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        # Pre-activation residual block 6: 320→320 at 2x2 spatial
        self.res6_bn = nn.BatchNorm2d(320)
        self.res6_act = nn.GELU()
        self.res6_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(320)
        self.final_act = nn.GELU()

        # Dual pooling
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.flatten = nn.Flatten()

        # FC head takes 640-dim input (320 avg + 320 max)
        self.classifier = nn.Sequential(
            nn.Linear(640, 320, bias=False),
            nn.BatchNorm1d(320),
            nn.GELU(),
            nn.Linear(320, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-activation residual block 5
        identity = x
        x = self.res5_bn(x)
        x = self.res5_act(x)
        x = self.res5_conv(x)
        x = x + identity

        # Pre-activation residual block 6
        identity = x
        x = self.res6_bn(x)
        x = self.res6_act(x)
        x = self.res6_conv(x)
        x = x + identity

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        # Dual pooling
        avg_out = self.avg_pool(x)
        max_out = self.max_pool(x)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return DualPoolResidualClassifier()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)