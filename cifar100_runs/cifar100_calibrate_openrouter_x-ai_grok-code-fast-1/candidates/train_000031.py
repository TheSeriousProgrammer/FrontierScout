"""
Current architecture: Fuses lite channel attention from train_000029 with multi-scale pooling aggregation.
Inspirations: Channel-gated attention for recalibration (Li et al., 2019), multi-resolution features for CIFAR-100 generalization (inspired by pyramid pooling notions in PSPNet), EfficientNet's stability (Ramachandran et al., 2017), moderated widths for balance (Tan & Le, 2019).
Changes: Add global max pool alongside avg in lite attention, concat pre-linear for richer spatial feats, keep 192 channels and 14 squeeze, targeting acc >0.25 at ms <0.12 via enhanced attention without bloat.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(48, 77, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(77)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(77, 192, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(192)
        self.relu3 = nn.SiLU()
        self.shortcut1 = nn.Conv2d(48, 77, kernel_size=1, stride=2)
        self.attn_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attn_maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.attn_fc1 = nn.Linear(192, 14)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(14, 192)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x + self.shortcut1(residual)
        x_tmp = self.relu3(self.bn3(self.conv3(x)))
        attn = self.attn_pool(x_tmp)
        attn_max = self.attn_maxpool(x_tmp)
        attn = torch.cat([attn, attn_max], dim=1).view(attn.size(0), -1)
        effective_channels = 192
        attn = self.attn_relu(self.attn_fc1(attn))
        attn = self.attn_fc2(attn).view(attn.size(0), 2, effective_channels // 2, 1, 1).sum(dim=1)
        x_tmp = x_tmp * attn
        x = nn.AdaptiveAvgPool2d((1, 1))(x_tmp)
        x = nn.Flatten()(x)
        x = nn.Linear(192, 100)(x)
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()