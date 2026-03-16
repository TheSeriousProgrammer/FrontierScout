"""
Current architecture: Hybrids train_000029's residuals/lite attention with train_000035's separable multi-scale (176 mid channels, 16 squeeze attn).
Inspirations: Residuals (He et al., 2016), lite attention (Li et al., 2019), MBConv separables (Tan & Le, 2019), multi-scale pooling (gen5).
Changes: Use partial dw at 64->88->176, insert multi-scale concat pre-attn, target acc >0.22 at ms <0.12 via gating flow richness.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 44, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(44)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(44, 70, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(70)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.dw2 = nn.Conv2d(70, 70, kernel_size=3, padding=1, groups=70)
        self.pw2 = nn.Conv2d(70, 176, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(176)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(176, 100)
        self.shortcut1 = nn.Conv2d(44, 70, kernel_size=1, stride=2)
        self.shortcut2 = nn.Conv2d(70, 176, kernel_size=1)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.attn_fc1 = nn.Linear(352, 16)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(16, 176)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x + self.shortcut1(residual)
        residual2 = x
        x = self.relu3(self.bn3(self.pw2(self.dw2(x))))
        x = x + self.shortcut2(residual2)
        avg_pool = self.pool3(x)
        max_pool = self.maxpool(x)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        attn = self.attn_relu(self.attn_fc1(pooled.squeeze(-1).squeeze(-1)))
        attn = self.attn_fc2(attn).unsqueeze(-1).unsqueeze(-1).expand_as(x)
        x = x * attn
        x = self.pool3(x)
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()