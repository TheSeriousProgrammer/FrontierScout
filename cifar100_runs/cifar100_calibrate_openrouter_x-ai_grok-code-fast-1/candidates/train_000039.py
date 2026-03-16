"""
Current architecture: Widens train_000035 MBConv separables (160->192 channels), trims attention squeeze to 12, keeps residuals/multi-scale.
Inspirations: MBConv expansions (Tan & Le, 2019), residuals (He et al., 2016), attention lite (Hu et al., 2018 trimmed), multi-scale pool gen5.
Changes: Increase pw2 to 192, attn_fc to 12, target acc >0.215 at ms <0.095 via capacity boost with controlled compression.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.dw1 = nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32)
        self.pw1 = nn.Conv2d(32, 64, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.dw2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64)
        self.pw2 = nn.Conv2d(64, 192, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(192)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(192, 100)
        self.shortcut = nn.Conv2d(64, 192, kernel_size=1)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.attn_fc1 = nn.Linear(192*2, 12)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(12, 192)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.pw1(self.dw1(x)))))
        residual = x
        x = self.relu3(self.bn3(self.pw2(self.dw2(x))))
        x += self.shortcut(residual)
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