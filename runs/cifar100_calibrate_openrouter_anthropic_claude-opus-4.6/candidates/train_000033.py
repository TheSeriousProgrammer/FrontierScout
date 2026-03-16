"""
Candidate 33: Focal Loss + train_000018's Residual Architecture

Inspiration: Every architectural modification to the accuracy champion has degraded
performance. This candidate tries a different axis of improvement: the LOSS FUNCTION.
Focal loss (Lin et al., 2017) down-weights easy examples and focuses training on hard
ones, which could be especially beneficial for CIFAR-100 with 100 classes where many
classes are visually similar.

Uses train_000018's architecture (5-block with residual at block 5, 0.335 acc, 0.120ms)
as the base, but upgrades to pre-activation residual ordering (proven better in Gen 4).
The loss function is focal loss with gamma=2.0.

Changes from parent train_000018:
- Switched to pre-activation residual ordering (BN→GELU→Conv + skip)
- Changed loss from CrossEntropyLoss to FocalLoss(gamma=2.0)
- Kept same architecture otherwise (40→80→160→320, single residual, FC 320→256→100)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification."""
    def __init__(self, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class PreActResidualFocalClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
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

        # Single pre-activation residual block at 2x2 spatial (320→320)
        self.res_bn = nn.BatchNorm2d(320)
        self.res_act = nn.GELU()
        self.res_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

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

        # Pre-activation residual
        identity = x
        x = self.res_bn(x)
        x = self.res_act(x)
        x = self.res_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return PreActResidualFocalClassifier()


loss_fn = FocalLoss(gamma=2.0)