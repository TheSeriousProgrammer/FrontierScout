"""
Current architecture: Combines train_000035's separable residuals with multi-scale pooling, fused with train_000029's lite attention (14 squeeze) in a moderate-width net.
Inspirations: EfficientNet MBConv bottlenecks (Tan & Le, 2019 scaled down), channel attention (Hu et al., 2018 lite), residuals for flow (He et al., 2016), multi-scale pooling (gen5 successes).
Changes: Merge dw/pw blocks at expanded 128 channels, insert multi-scale avg+max concat with attention post-sep, targeting acc >0.22 at ms <0.11 via nested capacity/efficiency.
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
        self.pw2 = nn.Conv2d(64, 128, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.SiLU()
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(128*2, 100)
        self.shortcut = nn.Conv2d(64, 128, kernel_size=1)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.attn_fc1 = nn.Linear(128*2, 14)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(14, 128)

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
        x = torch.cat([x, max_pool], dim=1)
        x = self.linear(self.flatten(x))
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()