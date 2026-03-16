"""
Candidate 1: Pure optimization of the parent architecture.
Inspiration: Parent baseline + modern best practices.
Changes: Added BatchNorm2d after each convolution and changed the activation to ReLU(inplace=True). We also added a small Dropout before the final layer and label smoothing to the loss. BatchNorm resolves trainability issues, boosting accuracy heavily without a substantial latency penalty.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def build_model() -> nn.Module:
    return ConvClassifier()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)