"""
Candidate 27: train_000021 + Bottleneck Residual Blocks

Inspiration: train_000021 (0.349 acc, 0.137ms) uses single 3x3 convs in its
pre-activation residual blocks. Bottleneck residuals (1x1→3x3→1x1) with a
channel squeeze provide more nonlinearities and potentially richer features
per residual block. At 2x2 spatial resolution, the 3x3 conv in the middle
operates on tiny feature maps, so the bottleneck is very cheap.

Changes from train_000021:
- Replace single 3x3 conv residuals with bottleneck (1x1→3x3→1x1, 320→160→160→320)
- Each bottleneck block has 3 BN+GELU+Conv layers vs 1 in the original
- More nonlinearities per residual block = richer feature transformations
- Same backbone: 40→80→160→320, same FC head: 320→256→100
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BottleneckResidualClassifier(nn.Module):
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

        # Bottleneck residual block 5: 320→160→160→320 at 2x2 spatial
        self.res5 = nn.Sequential(
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.Conv2d(320, 160, kernel_size=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.Conv2d(160, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.Conv2d(160, 320, kernel_size=1, bias=False),
        )

        # Bottleneck residual block 6: 320→160→160→320 at 2x2 spatial
        self.res6 = nn.Sequential(
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.Conv2d(320, 160, kernel_size=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.Conv2d(160, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.Conv2d(160, 320, kernel_size=1, bias=False),
        )

        # Final BN + activation after residuals
        self.final_bn = nn.BatchNorm2d(320)
        self.final_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Bottleneck residual block 5
        x = x + self.res5(x)

        # Bottleneck residual block 6
        x = x + self.res6(x)

        # Final normalization
        x = self.final_bn(x)
        x = self.final_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return BottleneckResidualClassifier()


loss_fn = nn.CrossEntropyLoss()