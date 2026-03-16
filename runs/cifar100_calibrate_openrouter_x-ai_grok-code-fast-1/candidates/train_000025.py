"""
Current architecture: Fuses moderate 1.2x width (58/93/269 channels) from train_000014 with scaled lite attention atop SiLU+residuals.
Inspirations: ResNet residuals, SiLU, lite SE gating, aiming acc >0.22 at ms <0.11 via scaled synergy.
Changes: 1.2x width, half-attn squeeze FC to 7, balancing capacity+gating over parent 0.2141/0.1359.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 58, kernel_size=3, padding=1)  # 48*1.2
        self.bn1 = nn.BatchNorm2d(58)
        self.relu = nn.SiLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(58, 93, kernel_size=3, padding=1)  # 77*1.2
        self.bn2 = nn.BatchNorm2d(93)
        self.relu2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(93, 269, kernel_size=3, padding=1)  # 224*1.2 approx
        self.bn3 = nn.BatchNorm2d(269)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(269, 100)
        self.shortcut1 = nn.Conv2d(58, 93, kernel_size=1, stride=2)
        # Scaled lite attention
        self.attn_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attn_fc1 = nn.Linear(269, 7)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(7, 269)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x + self.shortcut1(residual)
        x_tmp = self.relu3(self.bn3(self.conv3(x)))
        # Scaled lite attention
        attn = self.attn_pool(x_tmp)
        attn = self.attn_relu(self.attn_fc1(attn.squeeze(-1).squeeze(-1)))
        attn = self.attn_fc2(attn).unsqueeze(-1).unsqueeze(-1)
        x_tmp = x_tmp * attn
        x = self.pool3(x_tmp)
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()