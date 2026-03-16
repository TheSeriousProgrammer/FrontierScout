"""
Current architecture: Hybrids train_000020's lite attention with moderated width scaling (224->192 channels).
Inspirations: Channel-gated attention (Li et al., 2019), residual flows (He et al., 2016), width mults (Tan & Le, 2019).
Changes: Reduce channels to 192, keep squeeze at 14, targeting acc >0.213 (from parent's 0.2141) at ms <0.11 via balanced capacity/compression.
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
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(192, 100)
        self.shortcut1 = nn.Conv2d(48, 77, kernel_size=1, stride=2)
        # Lite attention
        self.attn_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attn_fc1 = nn.Linear(192, 14)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(14, 192)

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