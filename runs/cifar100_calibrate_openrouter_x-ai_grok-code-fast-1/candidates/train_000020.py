"""
Current architecture: Adds lite channel attention atop train_000014's wider SiLU+residuals, using global pool squeeze for gating.
Inspirations: Selective Kernel Units (Li et al., 2019) but lite, avoiding full SE (Hu et al., 2018 train_000009 hurt), ResNet residuals, SiLU activations.
Changes: Insert global avg pool + FC (224->14) + SiLU + FC (14->224) as scaling bias to mod conv output, lite over parent (0.2132 acc/0.1309 ms), aiming acc >0.225 at ms <0.13 via gating aid.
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
        self.conv3 = nn.Conv2d(77, 224, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(224)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(224, 100)
        self.shortcut1 = nn.Conv2d(48, 77, kernel_size=1, stride=2)
        # Lite attention
        self.attn_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attn_fc1 = nn.Linear(224, 14)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(14, 224)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        residual = x
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x + self.shortcut1(residual)
        x_tmp = self.relu3(self.bn3(self.conv3(x)))
        # Lite attention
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