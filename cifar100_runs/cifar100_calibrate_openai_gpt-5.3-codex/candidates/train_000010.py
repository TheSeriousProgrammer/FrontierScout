"""
Accuracy-oriented Rep-style CNN with modest width increase.

Inspiration:
- Best parent's plain Conv-BN-ReLU pyramid.
- Classic stage-wise widening for CIFAR-100 fine-grained classes.

Changes vs parents:
- Slightly widens late channels (to 192) for stronger class separation.
- Keeps simple dense conv path and no expensive attention branches.
- Adds one extra late refinement block to push accuracy frontier.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_bn_relu(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class RepStyleAccuracyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32, 1),
            conv_bn_relu(32, 32, 1),

            conv_bn_relu(32, 64, 2),
            conv_bn_relu(64, 64, 1),

            conv_bn_relu(64, 128, 2),
            conv_bn_relu(128, 128, 1),

            conv_bn_relu(128, 192, 2),
            conv_bn_relu(192, 192, 1),
            conv_bn_relu(192, 192, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(192, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return RepStyleAccuracyCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)