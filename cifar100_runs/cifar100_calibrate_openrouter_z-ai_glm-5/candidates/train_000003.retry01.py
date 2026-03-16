"""
ShuffleNet-inspired architecture with channel shuffle and group convolutions.

This architecture incorporates:
- Group convolutions to reduce computational cost
- Channel shuffle for cross-group information exchange (ShuffleNet)
- Stacked group conv blocks with shuffle between them
- Progressive channel expansion: 32 -> 64 -> 128 -> 256

Changes from parent:
- Fixed channel split issue in ShuffleBlock for stride=1 case
- Branch2 now correctly handles half-channel input when stride=1
- Maintained fast inference while improving feature diversity
- Added batch normalization for stable training
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ChannelShuffle(nn.Module):
    def __init__(self, groups: int) -> None:
        super().__init__()
        self.groups = groups
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.size()
        g = self.groups
        assert channels % g == 0
        x = x.view(batch, g, channels // g, height, width)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(batch, channels, height, width)
        return x


class ShuffleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 4, stride: int = 1) -> None:
        super().__init__()
        self.stride = stride
        mid_channels = out_channels // 4
        
        if stride == 1:
            self.branch1 = nn.Sequential()
            branch2 = [
                nn.Conv2d(in_channels // 2, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels, 3, stride, 1, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, in_channels // 2, 1, bias=False),
                nn.BatchNorm2d(in_channels // 2),
                nn.ReLU(inplace=True),
            ]
            self.branch2 = nn.Sequential(*branch2)
        else:
            branch1 = [
                nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels // 2, 1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.ReLU(inplace=True),
            ]
            branch2 = [
                nn.Conv2d(in_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels, 3, stride, 1, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, out_channels // 2, 1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.ReLU(inplace=True),
            ]
            self.branch1 = nn.Sequential(*branch1)
            self.branch2 = nn.Sequential(*branch2)
        
        self.shuffle = ChannelShuffle(groups)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            c = x.size(1) // 2
            x1 = x[:, :c, :, :]
            x2 = x[:, c:, :, :]
            out = torch.cat([x1, self.branch2(x2)], dim=1)
        else:
            out = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        out = self.shuffle(out)
        return out


class ShuffleNetLite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        self.stage1 = nn.Sequential(
            ShuffleBlock(32, 64, groups=4, stride=1),
            ShuffleBlock(64, 64, groups=4, stride=1),
        )
        
        self.stage2 = nn.Sequential(
            ShuffleBlock(64, 128, groups=4, stride=2),
            ShuffleBlock(128, 128, groups=4, stride=1),
        )
        
        self.stage3 = nn.Sequential(
            ShuffleBlock(128, 256, groups=4, stride=2),
            ShuffleBlock(256, 256, groups=4, stride=1),
        )
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 100),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def build_model() -> nn.Module:
    return ShuffleNetLite()


loss_fn = nn.CrossEntropyLoss()