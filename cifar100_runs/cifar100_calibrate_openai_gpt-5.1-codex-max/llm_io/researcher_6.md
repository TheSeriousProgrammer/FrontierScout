# researcher generation 6

## 1. user

```text
You are a Research LLM .
Generation: 6

Important constraints:
- You may use tool calls (`web_search` and `webfetch`) to discover new research in market before producing candidates when it helps.
- In web_search use bing backend (duckduckgo is allowed as fallback)
- If you want to read an arxiv paper use https://ar5iv.labs.arxiv.org/html/<arxiv_id> dont try to pull the pdfs
- If you already have enough context, you can generate candidates directly without tool calls.
- Return free-form reasoning if useful, but must include full file content for each designated filename.
- Include diffs/explanations before files if you want.
- Each file must export `build_model()` (no arguments, returns the model) and `loss_fn`.
- For each candidate file, include a short top of the file doc string speaking about the current architecture (sources of inspirations and your own shots) and then the changes you have added in hopes of outperforming its parents.
- Do not define or rely on hyperparameters in candidate files; the external evaluate() function owns optimization settings.
- Never set or fix random seeds in candidate code (for example, no `torch.manual_seed`, `numpy.random.seed`, `random.seed`, or deterministic-init tricks).
- Use exactly these designated file names and output order:
  train_000031.py, train_000032.py, train_000033.py, train_000034.py, train_000035.py
- Only return candidate model/loss code; the evaluator implementation is external and fixed.
- Never do more than 5 tools calls ***

Parents:
Parent train_000021, metrics={accuracy=0.2556, cpu_inference_ms=0.05513012890645541}, status=success
```python
"""
Fused+MBConv WideTail: based on the fast parent (train_000018) but widens late stages,
adds a 5x5 penultimate block and an extra stride-1 MBConv at the top width to boost accuracy
without heavy latency. Still uses SiLU+SE and a light fused stride-2 entry.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class FusedMBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
            ]
        layers += [
            nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            SEModule(mid_ch, reduction=se_red),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallHybridWideTail(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            FusedMBConv(16, 24, stride=2, expand=2),
            MBConv(24, 48, stride=2, expand=3, k=3, se_red=6),
            MBConv(48, 80, stride=2, expand=4, k=5, se_red=4),
            MBConv(80, 112, stride=1, expand=4, k=5, se_red=4),
            MBConv(112, 112, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(112, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallHybridWideTail()


loss_fn = nn.CrossEntropyLoss()
```
Parent train_000003, metrics={accuracy=0.2646, cpu_inference_ms=0.3933361015597825}, status=success
```python
"""
MobileNetV2/MBConv-inspired inverted residuals with SE.
- Inverted bottlenecks with depthwise convs and squeeze-and-excitation to boost accuracy.
- SiLU activations for smoother gradients.
- Lightweight channel sizes and stride-2 blocks keep compute low.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x)
        return x * scale


class MBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
            ]
        layers += [
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            SEModule(mid_ch),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class SmallMBNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.stages = nn.Sequential(
            MBConv(16, 24, stride=1, expand=3),
            MBConv(24, 32, stride=2, expand=3),
            MBConv(32, 48, stride=2, expand=3),
            MBConv(48, 96, stride=2, expand=4),
            MBConv(96, 96, stride=1, expand=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNet()


loss_fn = nn.CrossEntropyLoss()
```
Parent train_000027, metrics={accuracy=0.2378, cpu_inference_ms=0.04769289843764568}, status=success
```python
"""
FastWide Tail: lean stem, aggressive widening mid/late with two stride-1 top blocks (5x5 then 3x3) using SE MBConvs.
- Keeps compute low upfront (16-channel stem) but ramps width to recover accuracy.
- Mixed depthwise kernels (5x5 mid/top) and double top blocks aim to approach best accuracies while staying fast.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch

        layers = []
        if expand != 1:
            layers.extend([
                nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
            ])
        layers.extend([
            nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            SEModule(mid_ch),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallMBNetFastWide(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c0 = 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(),
        )
        self.stages = nn.Sequential(
            MBConv(c0, 24, stride=1, expand=3, k=3),
            MBConv(24, 40, stride=2, expand=3, k=5),
            MBConv(40, 72, stride=2, expand=3, k=5),
            MBConv(72, 112, stride=2, expand=4, k=3),
            MBConv(112, 128, stride=1, expand=4, k=5),
            MBConv(128, 128, stride=1, expand=4, k=3),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNetFastWide()


loss_fn = nn.CrossEntropyLoss()
```

Metrics to optimize:
- accuracy (maximize): Accuracy on CIFAR-100
- cpu_inference_ms (minimize): CPU inference milliseconds per sample

If seed code is present in parents, make it your absolute importance to atleast get one candidate which outperforms it all metrics

For the given parent snippets, propose candidates that improve the objective tradeoff profile.

Memory:
# Rolling lessons

[2026-03-16T02:57:17+00:00] Generation:0
- **Summary**
  - Best accuracy so far: train_000003 (MBConv+SE, SiLU) at 0.2646 acc, 0.39 ms.
  - Best latency: train_000001 (MobileNetV1-lite) at 0.020 ms with 0.1577 acc.
  - ConvMixer small: 0.2101 acc / 0.240 ms. ShuffleNetV2: 0.1774 acc / 0.107 ms. PreActResNet: 0.1819 acc / 0.42 ms.

- **Lessons**
  - Inverted residuals with SE and SiLU noticeably improved accuracy vs other light designs, even with modest width.
  - Depthwise-separable stacks without residuals are very fast but lag in accuracy.
  - ConvMixer blocks give a good speed/accuracy balance; width/depth tuning might further improve Pareto.
  - ShuffleNetV2 variant was reasonably fast but underperformed in accuracy—perhaps too narrow or shallow.
  - Pre-activation ResNet with small widths underutilized residual benefits; cost was high relative to accuracy.

- **Avoid Next**
  - Overly shallow/narrow ShuffleNet-style blocks without enough expansion or depth; accuracy suffers.
  - Heavy residual nets with small widths and many BatchNorms—latency penalty without commensurate accuracy gains.
  - Removing residual connections in depthwise-heavy models when aiming for higher accuracy.

- **Hypotheses**
  - Adding lightweight SE or channel attention to ConvMixer/ShuffleNet units could yield better accuracy with minimal latency hit.
  - Slightly wider stem and final head channels in MBConv stack (e.g., +10–20%) may push accuracy up while keeping <0.45 ms.
  - Introducing a brief warmup stem (two convs) before MBConv/ConvMixer might stabilize features and improve accuracy marginally.
  - A hybrid: a couple of residual depthwise-separable blocks early, then MBConv with SE, could balance speed/accuracy better.
[2026-03-16T02:58:07+00:00] Generation:1
- **Summary (generation summary)**
  - Best accuracy still: MBConv+SE (train_000003) at 0.2646 / 0.393 ms.
  - New Pareto star: train_000006 (widened MBConv with 2-layer stem, mixed 3/5 dw kernels) at 0.2581 / 0.108 ms — much faster with near-best accuracy.
  - Other variants underperformed: ConvMixer+SE (0.2068 / 0.270 ms), GhostNet-lite (0.1824 / 0.034 ms), ShuffleSE (0.1612 / 0.021 ms), MobileNetV1+SE+h-swish (0.1645 / 0.063 ms).

- **Lessons (lessons learnt)**
  - Two-layer stem + slightly wider MBConv stack with SE/SiLU and selective 5x5 depthwise improves accuracy-speed balance.
  - Adding SE to ConvMixer without changing width/depth increased latency and hurt accuracy.
  - Ghost-style cheap ops kept speed but lost too much accuracy.
  - ShuffleNetV2 with modest widths remains very fast but accuracy lags; SE in downsample branch not sufficient.
  - Depthwise-separable with SE+h-swish modestly improves over vanilla MobileNetV1 but still trails MBConv approaches.

- **Avoid Next (what to avoid in the coming future)**
  - Over-attending ConvMixer blocks without width/depth gains—latency hit with no accuracy benefit.
  - Too-narrow Shuffle/Ghost variants; accuracy drops below acceptable range even if very fast.
  - Large block counts with BatchNorm-heavy designs that push latency >0.25 ms without accuracy gains.

- **Hypotheses (Your Hypotheses)**
  - Further tune the MBConv+SE design: modestly increase mid/late widths or add one more block while keeping stride pattern, aiming for >0.264 acc with latency <0.15 ms.
  - Use mixed kernel sizes (3/5) selectively and perhaps one stride-1 double block at top width to lift accuracy.
  - Explore h-swish or GELU in MBConv in place of SiLU only if latency stays low; SiLU currently strong.
  - Lightweight squeeze-excitation remains valuable; keep reduction mild (e.g., /4) in key stages.
[2026-03-16T02:59:12+00:00] Generation:2
- **Summary (generation summary)**
  - No new candidate beat prior best accuracy (0.2646, train_000003) or the best speed/accuracy Pareto (0.2581 @ 0.108 ms, train_000006).
  - Top newcomers: train_000015 reached 0.2496 @ 0.119 ms; train_000011 0.2465 @ 0.101 ms (slightly faster). Others lagged in accuracy despite speed (e.g., train_000012 0.1952 @ 0.039 ms).

- **Lessons (lessons leant)**
  - Adding an extra high-width MBConv (train_000011) modestly increased depth but did not surpass the base wide MBConv; accuracy dipped slightly vs parent.
  - Fused-first hybrid (train_000015) produced only minor gains over parent but at a latency cost; the fused start didn’t meaningfully improve accuracy.
  - Mixed-kernel split depthwise (train_000013) increased latency and underperformed; the kernel mix didn’t translate into accuracy gains.
  - GhostNet tweaks with h-swish and higher hidden (train_000014) raised latency slightly and still underperformed in accuracy; Ghost variants remain weaker here.
  - Extreme slimming for speed (train_000012) confirmed the speed–accuracy tradeoff: very fast but accuracy dropped below acceptable range.

- **Avoid Next (what to avoid in the coming future)**
  - Extra tail depth without width increase on MBConv stacks; it adds latency without clear accuracy gains.
  - Split depthwise kernel mixes that add overhead; they did not improve accuracy in this regime.
  - Pushing Ghost-style expansions without stronger evidence; returns remain weak relative to MBConv+SE.
  - Over-fusing early stages unless paired with more impactful architecture changes; minor fused tweaks alone didn’t help.

- **Hypotheses (Your Hypotheses)**
  - Slightly widen late-stage channels (e.g., 120–128) while keeping block count unchanged and maintaining two-layer stem could lift accuracy without big latency hit (<0.15 ms target).
  - Introduce one additional stride-1 MBConv in the mid-stage (pre-final width) rather than only at the top, to enrich features with limited cost.
  - Try reducing SE reduction ratio (e.g., from /4 to /6 or /8) selectively in early blocks to save compute while keeping SE in later, wider blocks.
  - Explore h-swish in MBConv (not Ghost) only if widths stay modest; SiLU remains strong but h-swish may slightly speed up without large accuracy loss.
[2026-03-16T03:00:05+00:00] Generation:3
- **Summary (generation summary)**
  - Best accuracy still: train_000003 at 0.2646 / 0.393 ms. Best Pareto remains train_000006 from earlier (0.2581 / 0.108 ms).
  - New Gen3 results: train_000016 hit 0.2348 @ 0.090 ms (faster but below top accuracy), train_000018 0.2415 @ 0.049 ms (good speed, accuracy below leaders). Very fast but low-acc: train_000017 0.1793 @ 0.025 ms; train_000019 0.1388 @ 0.022 ms. Ghost-SE (train_000020) underperformed both in accuracy (0.1807) and latency (0.210 ms).
- **Lessons (lessons leant)**
  - Adding mid-depth block and widened tail (train_000016) improved accuracy vs ultra-fast baselines but did not beat prior MBConv variants; speed improved vs train_000003.
  - Early fused + MBConv hybrid (train_000018) delivered a strong latency (0.049 ms) with mid accuracy (0.2415), showing fused entry + compact stack is promising for speed.
  - h-swish MBConv-lite (train_000017) kept latency extremely low but lost too much accuracy.
  - Residual depthwise-separable + SE (train_000019) remained very fast but accuracy collapsed—insufficient capacity.
  - Ghost bottlenecks with SE and moderate widths (train_000020) didn’t recover accuracy and added latency.
- **Avoid Next (what to avoid in the coming future)**
  - Over-slimming width/expansion even with SE/h-swish—accuracy drops below useful range.
  - Ghost bottlenecks in this regime; they haven’t matched MBConv accuracy and sometimes cost latency.
  - Pure depthwise-separable residual stacks with small widths; accuracy remains poor.
- **Hypotheses (Your Hypotheses)**
  - Slightly widen the best fast MBConv configs (e.g., extend train_000018 widths or add one more stride-1 block) to push accuracy toward 0.26 while keeping latency <0.07 ms.
  - Mix a single 5x5 depthwise in late stage of the fastest stack to boost accuracy with minimal cost.
  - Revisit train_000006-style two-layer stem + wider MBConv, but trim one block or narrow early stages to reach ~0.25–0.27 acc at ≤0.09 ms.
[2026-03-16T03:01:06+00:00] Generation:4
- **Summary (generation summary)**
  - Best new accuracy this gen: train_000021 at 0.2556 acc / 0.055 ms (fast and competitive but still below the all-time 0.2646 and below the 0.2581@0.108 ms Pareto from prior).
  - Fastest this gen: train_000024 at 0.1931 acc / 0.0178 ms (speed gained, accuracy too low).
  - Other candidates: train_000022 at 0.2284 / 0.054 ms; train_000023 at 0.2199 / 0.0478 ms; train_000025 at 0.2234 / 0.0483 ms.

- **Lessons (lessons leant)**
  - Widening late stages with one extra top block (000021) improved accuracy over parent 000018 and remained very fast (~0.055 ms), showing tail widening plus 5x5 helps without much latency.
  - Two-layer stem + deeper/wider tail (000022) didn’t beat 000021; added stem depth didn’t translate to accuracy gain.
  - Mixed-kernel with 120-head (000023) reduced latency but also accuracy; single fused start plus limited depth wasn’t enough capacity.
  - MobileNetV3-ish H-Swish fused design (000024) achieved extreme speed but accuracy collapsed—Ghost-like limitations persist.
  - Adding multiple top blocks with reduced expansion (000025) didn’t lift accuracy meaningfully; capacity still limited.

- **Avoid Next (what to avoid in the coming future)**
  - Over-slim H-Swish/fused MobileNetV3-lite designs; accuracy falls below usable range.
  - Adding extra stem depth without boosting mid/late capacity; cost without benefit.
  - Too-small expansions on top blocks; accuracy gains are negligible.

- **Hypotheses (Your Hypotheses)**
  - Build on 000021: slightly widen mid (e.g., 24→36 or 48→56) or add one more stride-1 block at the widest stage to target ~0.26–0.27 acc while keeping latency <0.07 ms.
  - Try a two-stage tail: 80→112→128 with two stride-1 blocks (3x3 then 5x5) and modest expansions to enhance accuracy at small latency cost.
  - Consider SE reduction tuning (e.g., reduce to /6 in early blocks, keep /4 in wide blocks) to shave compute while retaining representational strength.
[2026-03-16T03:01:59+00:00] Generation:5
- **Summary (generation summary)**
  - None of the Gen5 candidates beat the prior best accuracy (0.2646, train_000003) or the Pareto leader (0.2581 @ 0.108 ms, train_000006).
  - Best accuracy this gen: train_000028 at 0.2538 acc / 0.0716 ms (good speed, accuracy below leaders).
  - Other results: train_000030 at 0.2508 / 0.1245 ms; train_000026 at 0.2475 / 0.1427 ms; train_000029 at 0.2456 / 0.0997 ms; train_000027 fastest at 0.0477 ms but only 0.2378 acc.

- **Lessons (lessons leant)**
  - Fused entry + MBConv (000028) provided a strong speed/accuracy balance, outperforming other Gen5 attempts and remaining quick (~0.07 ms).
  - Larger tail with extra block (000026) and ECA swap (000029) did not surpass fused-entry variant and increased latency.
  - Aggressively wide tail on a slim stem (000027) preserved speed but hurt accuracy too much.
  - ConvMixer+MB hybrid (000030) landed mid-pack: acceptable accuracy but slower than 000028 for similar accuracy.

- **Avoid Next (what to avoid in the coming future)**
  - Over-widening tails or adding extra top blocks without sufficient gain—latency climbs without beating the fused-entry approach.
  - Swapping SE for ECA in this regime; it did not improve the trade-off.
  - Ultra-slim stems with very wide tails (000027 pattern) that drop accuracy despite strong speed.

- **Hypotheses (Your Hypotheses)**
  - Refine fused-entry MBConv: modestly widen late stages (e.g., 120→128) and/or add one stride-1 block while keeping latency <0.08 ms to target ≥0.26 acc.
  - Retain two-layer stem from the best parent with a single fused first block to mix benefits of richer low-level features and reduced overhead.
  - Adjust expansion ratios (3–4) per stage and possibly reduce SE reduction in early blocks to save compute while keeping SE in wider stages.



# Recent entries

# Experiments

Append-only history of trial inputs, suggestions, and outcomes.

Output format accepted:
Markdown explanation on what you are planning to do with each of the variations one after the other (This for documentation purposes)
Markdown sections with `### FILE: <name>.py` followed by a python code block.
```

## 2. assistant

```text
Below are five architectural variants aimed at nudging accuracy upward while preserving the strong latency profile established by the fast fused+MBConv parents. I vary mid/late widths, add selective extra stride-1 blocks, and tune SE reduction ratios to balance compute and capacity.

### FILE: train_000031.py
```python
"""
Fused+MBConv WideTail v2: builds on the fast fused entry from train_000021, but modestly widens mid/late stages and adds a slightly broader tail.
- Fused 3x3 stride-2 entry for speed, then MBConv with SE/SiLU.
- Mid stage widened (24->56, 56->88) and tail lifted to 128 with two stride-1 blocks (5x5 then 3x3) to recover accuracy while keeping latency low.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class FusedMBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_ch),
                    nn.SiLU(),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
                SEModule(mid_ch, reduction=se_red),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallHybridWideTailV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            FusedMBConv(16, 24, stride=2, expand=2),
            MBConv(24, 56, stride=2, expand=3, k=3, se_red=6),
            MBConv(56, 88, stride=2, expand=4, k=5, se_red=4),
            MBConv(88, 120, stride=1, expand=4, k=5, se_red=4),
            MBConv(120, 128, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallHybridWideTailV2()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000032.py
```python
"""
Dual-Fused Entry + Triple Tail: keeps the speedy fused start but adds a residual fused stride-1 block and a three-block stride-1 tail to lift accuracy.
- Two fused convs upfront (stride-2 then stride-1) for richer low-level features at low cost.
- MBConv stages with SE/SiLU, mixed 3x3/5x5, and an extra stride-1 top block at widened width to enhance capacity.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class FusedMBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_ch),
                    nn.SiLU(),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
                SEModule(mid_ch, reduction=se_red),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallHybridTripleTail(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            FusedMBConv(16, 24, stride=2, expand=2),
            FusedMBConv(24, 24, stride=1, expand=2),
            MBConv(24, 48, stride=2, expand=3, k=3, se_red=6),
            MBConv(48, 80, stride=2, expand=4, k=5, se_red=4),
            MBConv(80, 112, stride=1, expand=4, k=5, se_red=4),
            MBConv(112, 112, stride=1, expand=4, k=3, se_red=4),
            MBConv(112, 128, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallHybridTripleTail()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000033.py
```python
"""
Downsampled Stem MBConv Deep Tail: trims latency with a stride-2 stem, then retains MBConv+SE depth with a widened tail.
- Stem downsamples immediately to save compute.
- Uses mixed 3x3/5x5 depthwise kernels and SE/SiLU throughout.
- Tail widened to 136 with two stride-1 blocks to regain accuracy lost by the cheaper stem.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_ch),
                    nn.SiLU(),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
                SEModule(mid_ch, reduction=se_red),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallMBNetDeepTail(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            MBConv(16, 24, stride=1, expand=3, k=3, se_red=4),
            MBConv(24, 40, stride=2, expand=3, k=3, se_red=4),
            MBConv(40, 72, stride=2, expand=3, k=5, se_red=4),
            MBConv(72, 112, stride=2, expand=4, k=3, se_red=4),
            MBConv(112, 136, stride=1, expand=4, k=5, se_red=4),
            MBConv(136, 136, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(136, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNetDeepTail()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000034.py
```python
"""
Fused Entry + SE-Tuned MBConv: keeps the fused stride-2 start, reduces SE cost early (higher reduction) and preserves strong SE later.
- Early SE uses reduction 8/6 to save compute; wide stages keep reduction 4.
- Mixed 3x3/5x5 depthwise and widened tail to 128 for accuracy, aiming to stay fast.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class FusedMBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int, expand: int) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_ch),
                    nn.SiLU(),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
                SEModule(mid_ch, reduction=se_red),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallHybridSETuned(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            FusedMBConv(16, 24, stride=2, expand=2),
            MBConv(24, 48, stride=2, expand=3, k=3, se_red=8),
            MBConv(48, 80, stride=2, expand=4, k=5, se_red=6),
            MBConv(80, 112, stride=1, expand=4, k=5, se_red=4),
            MBConv(112, 128, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallHybridSETuned()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000035.py
```python
"""
Fast Downsampled Stem + Compact MBConv Tail: uses a stride-2 stem to cut early compute, then a compact MBConv stack with widened tail to recover accuracy.
- Immediate downsampling for speed, followed by mixed 3x3/5x5 depthwise with SE/SiLU.
- Tail stabilized at 120 channels with two stride-1 blocks to keep capacity without heavy cost.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        squeezed = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, squeezed, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(squeezed, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, stride: int, expand: int, k: int = 3, se_red: int = 4
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_ch),
                    nn.SiLU(),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(mid_ch, mid_ch, kernel_size=k, stride=stride, padding=k // 2, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.SiLU(),
                SEModule(mid_ch, reduction=se_red),
                nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        if self.use_res:
            y = y + x
        return y


class SmallMBNetFastCompact(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            MBConv(16, 32, stride=1, expand=3, k=3, se_red=4),
            MBConv(32, 64, stride=2, expand=3, k=3, se_red=4),
            MBConv(64, 96, stride=2, expand=4, k=5, se_red=4),
            MBConv(96, 120, stride=1, expand=4, k=5, se_red=4),
            MBConv(120, 120, stride=1, expand=4, k=3, se_red=4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(120, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def build_model() -> nn.Module:
    return SmallMBNetFastCompact()


loss_fn = nn.CrossEntropyLoss()
```
```

## 3. user

```text
Evaluation Outcomes: 
<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t001_train_000031</trial_id>
  <generation>6</generation>
  <candidate_name>train_000031</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.1-codex-max/candidates/train_000031.py</candidate_file>
  <parent_names>
    <item>train_000021</item>
    <item>train_000003</item>
    <item>train_000027</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2362</score>
  <metric_values>{'accuracy': 0.2362, 'cpu_inference_ms': 0.06342728515562612}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:02:29+00:00</created_at>
  <completed_at>2026-03-16T03:02:33+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t002_train_000032</trial_id>
  <generation>6</generation>
  <candidate_name>train_000032</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.1-codex-max/candidates/train_000032.py</candidate_file>
  <parent_names>
    <item>train_000021</item>
    <item>train_000003</item>
    <item>train_000027</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2309</score>
  <metric_values>{'accuracy': 0.2309, 'cpu_inference_ms': 0.07977769140765645}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:02:33+00:00</created_at>
  <completed_at>2026-03-16T03:02:36+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t003_train_000033</trial_id>
  <generation>6</generation>
  <candidate_name>train_000033</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.1-codex-max/candidates/train_000033.py</candidate_file>
  <parent_names>
    <item>train_000021</item>
    <item>train_000003</item>
    <item>train_000027</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2323</score>
  <metric_values>{'accuracy': 0.2323, 'cpu_inference_ms': 0.04824278125070691}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:02:36+00:00</created_at>
  <completed_at>2026-03-16T03:02:40+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t004_train_000034</trial_id>
  <generation>6</generation>
  <candidate_name>train_000034</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.1-codex-max/candidates/train_000034.py</candidate_file>
  <parent_names>
    <item>train_000021</item>
    <item>train_000003</item>
    <item>train_000027</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.246</score>
  <metric_values>{'accuracy': 0.246, 'cpu_inference_ms': 0.05400001171906865}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:02:40+00:00</created_at>
  <completed_at>2026-03-16T03:02:43+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t005_train_000035</trial_id>
  <generation>6</generation>
  <candidate_name>train_000035</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.1-codex-max/candidates/train_000035.py</candidate_file>
  <parent_names>
    <item>train_000021</item>
    <item>train_000003</item>
    <item>train_000027</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2561</score>
  <metric_values>{'accuracy': 0.2561, 'cpu_inference_ms': 0.07183432422053215}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:02:43+00:00</created_at>
  <completed_at>2026-03-16T03:02:47+00:00</completed_at>
</trial>


In a bulletin Markdown Structure Return your analysis for the following sections.
Sections:
    Summary (generation summary)
    Lessons (lessons leant)
    Avoid Next (what to avoid in the coming future)
    Hypotheses (Your Hypotheses)
The notes which you share right now will be concatenated to your memory in the next generation run (to avoid context blow up)
```

## 4. assistant

```text
- **Summary (generation summary)**
  - New best this gen: train_000035 at 0.2561 acc / 0.0718 ms — strong speed/accuracy but still below all-time best accuracy (0.2646) and below prior Pareto (0.2581 @ 0.108 ms) on accuracy, yet faster.
  - train_000034: 0.246 acc / 0.054 ms; train_000033: 0.2323 acc / 0.0482 ms; train_000031: 0.2362 acc / 0.0634 ms; train_000032: 0.2309 acc / 0.0798 ms.
  - None surpassed train_000003 accuracy, but 000035 offers a compelling fast profile with accuracy close to Pareto leader.

- **Lessons (lessons leant)**
  - Downsampled stem + modest width (000035) gives a strong balance: ~0.256 acc with good latency (~0.072 ms).
  - SE tuning with higher reduction early (000034) improved latency while keeping reasonable accuracy but didn’t beat wider compact design.
  - Aggressive widening mid/late without careful depth (000031) did not improve accuracy and added some latency.
  - Dual fused entry with triple tail (000032) added depth/latency without accuracy gain.
  - Deep tail with stride-2 stem (000033) stayed fast but sacrificed accuracy vs 000035.

- **Avoid Next (what to avoid in the coming future)**
  - Over-widening mid/late without sufficient gains (e.g., 000031-style width jumps) — cost without accuracy benefit.
  - Adding extra fused early blocks or triple-tail depth (000032) that inflate latency without lifting accuracy.
  - Excessively cheap SE (high reduction) when accuracy is the priority; modest savings didn’t pay off enough.

- **Hypotheses (Your Hypotheses)**
  - Start from 000035: slightly widen tail (e.g., 120→128) or add one stride-1 block at top with minimal latency hit (<0.085 ms) to push accuracy toward ≥0.26.
  - Incorporate a single fused stride-1 after stem in the 000035 pattern to enrich low-level features with small overhead.
  - Try mixed SE reduction: keep reduction 4 in wide blocks, modestly higher (6) mid-stage, to save compute while preserving tail strength.
  - Explore swapping the 3x3 in the first MBConv of 000035 to 5x5 only if latency remains under target; selective larger kernel late may help accuracy.
```
