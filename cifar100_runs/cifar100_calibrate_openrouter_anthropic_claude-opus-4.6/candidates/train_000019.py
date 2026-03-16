"""
Candidate 19: Fast 4-block CNN with GELU (speed-focused Pareto pusher)

Inspiration: train_000011 (0.293 acc, 0.064ms) is the fast Pareto point using
ReLU. train_000015 showed GELU can help accuracy. This candidate tests whether
simply switching train_000011 from ReLU to GELU (plus a slightly larger FC
hidden dim) can squeeze out a bit more accuracy without meaningfully
increasing inference time.

Also trying slightly wider channels (36→72→144→288) as a gentle ~12% width
increase that should have minimal speed impact but could capture more features.

Changes from train_000011:
- Switched ReLU → GELU
- Slightly wider: 36→72→144→288 (was 32→64→128→256)
- Slightly larger FC head: 288→224→100 (was 256→192→100)
- Same 4-block structure, targeting ~0.07ms inference
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FastGELUClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 36, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(36, 72, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(72),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(72, 144, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(144),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(144, 288, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(288),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(288, 224, bias=False),
            nn.BatchNorm1d(224),
            nn.GELU(),
            nn.Linear(224, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FastGELUClassifier()


loss_fn = nn.CrossEntropyLoss()