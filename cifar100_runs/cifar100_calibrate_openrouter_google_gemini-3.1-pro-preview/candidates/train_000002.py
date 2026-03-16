"""
Candidate 2: FastResNet small.
Inspiration: DAWNBench winning FastResNet / ResNet-9.
Changes: Added a pre-activation layer and two residual layers with basic blocks. By using skip connections, gradients flow significantly better. Channels are kept minimal (64 and 128) to ensure extremely low CPU inference time.
"""
from __future__ import annotations

import torch
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + x)

class TinyResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prep = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResBlock(64)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResBlock(128)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 100)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prep(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.pool(x)
        return self.classifier(x)

def build_model() -> nn.Module:
    return TinyResNet()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)