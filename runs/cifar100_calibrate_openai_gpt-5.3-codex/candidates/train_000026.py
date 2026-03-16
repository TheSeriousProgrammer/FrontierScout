"""
Lean CSP-Mixer fusion network for CIFAR-100.

Inspiration:
- train_000022's strong CSP-refine + single mixer efficiency.
- train_000025's lesson that combining conv-style and token-style summaries can improve accuracy.

Changes added here:
- Keeps a CPU-friendly strided conv backbone and CSP low-resolution refinement.
- Uses one compact 4x4 mixer block (cheap global interaction).
- Fuses pooled-conv and token-mixed representations with a learned gate, then uses a single classifier
  (lighter than full dual-head logits fusion) to target a better accuracy/latency balance.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class CSPRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        left = channels // 2
        right = channels - left
        self.left = left
        self.conv1 = nn.Conv2d(right, right, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(right)
        self.conv2 = nn.Conv2d(right, right, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(right)
        self.act = nn.ReLU(inplace=True)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xa, xb = x[:, : self.left], x[:, self.left :]
        y = self.act(self.bn1(self.conv1(xb)))
        y = self.bn2(self.conv2(y))
        xb = self.act(xb + y)
        return self.fuse(torch.cat([xa, xb], dim=1))


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.n2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.n1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.n2(x))
        return x


class LeanGatedCSPMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 88
        self.stem = nn.Sequential(
            cbr(3, 32, 1),     # 32x32
            cbr(32, 64, 2),    # 16x16
            cbr(64, 96, 2),    # 8x8
            cbr(96, 128, 2),   # 4x4
        )
        self.refine = CSPRefine(128)
        self.proj = nn.Sequential(
            nn.Conv2d(128, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=20, channel_hidden=176)
        self.norm = nn.LayerNorm(dim)

        self.gate = nn.Linear(dim * 2, dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.refine(self.stem(x)))              # [B, 88, 4, 4]
        conv_feat = x.mean(dim=(2, 3))                        # [B, 88]

        tok = x.flatten(2).transpose(1, 2)                    # [B, 16, 88]
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)                 # [B, 88]

        g = torch.sigmoid(self.gate(torch.cat([conv_feat, tok_feat], dim=1)))
        fused = conv_feat + g * tok_feat
        return self.head(fused)


def build_model() -> nn.Module:
    return LeanGatedCSPMixer()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.075)