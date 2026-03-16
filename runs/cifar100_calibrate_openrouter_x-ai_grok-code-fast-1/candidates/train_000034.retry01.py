"""
Current architecture: Evolves train_000029 with dropout-tuned residuals, moderated scaling, and pooling refinements.
Inspirations: Attention gating with scaling (Li et al., 2019 adapted), dropout regularization (Srivastava et al., 2014), residual depth (He et al., 2016), multi-scale pooling hints.
Changes: Add 0.05 dropout post-BN, widen channels 192->224 subtly, integrate lite attention with avg pool, expecting acc >0.23 at ms <0.12 via stabilized attention flow.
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
        self.dropout1 = nn.Dropout(0.05)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(48, 77, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(77)
        self.relu2 = nn.SiLU()
        self.dropout2 = nn.Dropout(0.05)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(77, 224, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(224)
        self.relu3 = nn.SiLU()
        self.dropout3 = nn.Dropout(0.05)
        self.shortcut1 = nn.Conv2d(48, 77, kernel_size=1, stride=2)
        self.attn_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.attn_fc1 = nn.Linear(224, 14)
        self.attn_relu = nn.SiLU()
        self.attn_fc2 = nn.Linear(14, 224)
        self.classifier = nn.Linear(224, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout1(self.pool1(self.relu(self.bn1(self.conv1(x)))))
        residual = x
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = x + self.shortcut1(residual)
        x_tmp = self.dropout3(self.relu3(self.bn3(self.conv3(x))))
        attn = self.attn_pool(x_tmp)
        attn = self.attn_relu(self.attn_fc1(attn.squeeze(-1).squeeze(-1)))
        attn = self.attn_fc2(attn).unsqueeze(-1).unsqueeze(-1)
        x_tmp = x_tmp * attn
        x = nn.AdaptiveAvgPool2d((1, 1))(x_tmp)
        x = nn.Flatten()(x)
        x = self.classifier(x)
        return x


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()