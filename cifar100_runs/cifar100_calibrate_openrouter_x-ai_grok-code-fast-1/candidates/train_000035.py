"""
Current architecture: Combines separable residuals with lite attention for hybrid efficiency.
Inspirations: EfficientNet MBConv bottlenecks (Tan & Le, 2019 scaled down), channel attention (Hu et al., 2018 lite), residuals for flow (He et al., 2016), multi-scale pooling.
Changes: Merge dw/pw blocks on BN+SiLU, add attention with 14 squeeze, insert multi-scale avg+max concat pre-linear, targeting acc >0.24 at ms <0.11 via nested capacity/efficiency.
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
        self.pw2 = nn.Conv2d(64, 160, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(160)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(160, 100)
        self.shortcut = nn.Conv2d(64, 160, kernel_size=1)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.attn_fc1 = nn.Linear(160*2, 14)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(14, 160)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.pw1(self.dw1(x)))))
        residual = x
        x = self.relu3(self.bn3(self.pw2(self.dw2(x))))
        x += self.shortcut(residual.view(residual.size(0), residual.size(1), 1, 1).expand_as(x))
        avg_pool = self.pool3(x)
        max_pool = self.maxpool(x)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        attn = self.attn_relu(self.attn_fc1(pooled.squeeze(-1).squeeze(-1)))
        attn = self.attn_fc2(attn).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 1, 1, 1)[:, :160]
        x = x * attn[..., :x.size(2), :x.size(3)]
        x = self.pool3(x)
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()