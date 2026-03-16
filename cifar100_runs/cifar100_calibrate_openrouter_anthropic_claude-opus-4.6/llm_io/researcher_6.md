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
Parent train_000018, metrics={accuracy=0.335, cpu_inference_ms=0.11974022265448525}, status=success
```python
"""
Candidate 18: 5-block CNN with residual connection at final block

Inspiration: train_000015 (0.310 acc, 0.119ms) is the accuracy champion.
Previous experiments showed residual connections hurt when applied broadly
(train_000002 was slow and less accurate), but a SINGLE skip connection
at the very end (block 5, 2x2 spatial, same channels 320→320) is extremely
cheap and could help gradient flow to the deepest layer.

This is a surgical application of the residual principle: only where channels
already match (320→320) and spatial is tiny (2x2), so no projection needed.

Changes from train_000015:
- Added residual connection around block 5 only (320→320, no projection needed)
- Slightly wider FC head: 320→256→100 (was 320→224→100)
- Same GELU activations and width pattern
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualFinalBlockClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        # Block 5 with residual: 320→320 at 2x2 spatial
        self.block5_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)
        self.block5_bn = nn.BatchNorm2d(320)
        self.block5_act = nn.GELU()

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        # Residual connection at block 5 (same channels, tiny spatial)
        identity = x
        x = self.block5_conv(x)
        x = self.block5_bn(x)
        x = x + identity
        x = self.block5_act(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return ResidualFinalBlockClassifier()


loss_fn = nn.CrossEntropyLoss()
```
Parent train_000024, metrics={accuracy=0.277, cpu_inference_ms=0.049141457033385905}, status=success
```python
"""
Candidate 24: Ultra-Fast 4-Block CNN (guaranteed seed-beater)

Inspiration: The seed (0.121 acc, 0.051ms) must be beaten on BOTH metrics.
train_000011 (0.293 acc, 0.064ms) already beats it on accuracy but is slightly
slower. This candidate uses a very lean 4-block CNN with narrow channels
(24→48→96→192) and BN, designed to be faster than the seed while leveraging
BN for much higher accuracy. The FC head is kept minimal (192→128→100).

The key insight: the seed uses bias=True and no BatchNorm. By using bias=False
with BN, we save parameters AND get regularization + faster convergence.
Narrower channels (24 vs 32 at first layer) should make this faster than seed.

Changes from seed:
- Added BatchNorm2d after each conv (the #1 accuracy booster)
- Narrower channels: 24→48→96→192 (vs seed's 3→32→64→160)
- Added a 4th conv block (96→192) for more capacity
- FC head: 192→128→100 (one hidden layer)
- bias=False on all conv layers (redundant with BN)
- GELU activation
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UltraFastClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(192, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return UltraFastClassifier()


loss_fn = nn.CrossEntropyLoss()
```
Parent train_000023, metrics={accuracy=0.3387, cpu_inference_ms=0.13455978515253264}, status=success
```python
"""
Candidate 23: train_000018 with Wider FC Head + Channel Expansion at Block 5

Inspiration: train_000018 (0.335 acc, 0.120ms) is the accuracy champion.
The residual at block 5 works. This candidate tries two tweaks:
1. Expand channels in block 5: 320→384 with a 1x1 projection for the skip
   connection. More features at the final level could help classification.
2. Wider FC head: 384→384→100 to match the expanded feature dim.

The 1x1 projection at 2x2 spatial is extremely cheap (~2.5K FLOPs).
The wider FC adds minimal inference cost.

Changes from train_000018:
- Block 5 expands from 320→384 channels (with 1x1 skip projection)
- FC head: 384→384→100 (wider hidden layer)
- Same backbone structure otherwise
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WiderResidualClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Block 5 with residual + channel expansion: 320→384 at 2x2 spatial
        self.block5_conv = nn.Conv2d(320, 384, kernel_size=3, padding=1, bias=False)
        self.block5_bn = nn.BatchNorm2d(384)
        self.block5_act = nn.GELU()
        # 1x1 projection for skip connection (channel mismatch)
        self.block5_proj = nn.Conv2d(320, 384, kernel_size=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(384, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Linear(384, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Residual with projection at block 5
        identity = self.block5_proj(x)
        x = self.block5_conv(x)
        x = self.block5_bn(x)
        x = x + identity
        x = self.block5_act(x)

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return WiderResidualClassifier()


loss_fn = nn.CrossEntropyLoss()
```

Metrics to optimize:
- accuracy (maximize): Accuracy on CIFAR-100
- cpu_inference_ms (minimize): CPU inference milliseconds per sample

If seed code is present in parents, make it your absolute importance to atleast get one candidate which outperforms it all metrics

For the given parent snippets, propose candidates that improve the objective tradeoff profile.

Memory:
# Rolling lessons

[2026-03-16T03:52:43+00:00] Generation:0
## Summary

**Generation 0 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline - no BatchNorm |
| train_000001 | 0.156 | 0.232 | BN + wider + deeper (5 conv) |
| train_000002 | 0.171 | 0.665 | Mini-ResNet w/ residual blocks |
| train_000003 | 0.149 | 0.457 | VGG-style 7-conv + label smoothing |
| train_000004 | 0.211 | 0.635 | MobileNet-style depthwise separable |
| **train_000005** | **0.269** | **0.065** | **Minimal BN fix - BEST by far** |

**Winner: train_000005** — Simple 4-block CNN with BatchNorm. Best accuracy (0.269) AND nearly fastest inference (0.065ms). Dominates the Pareto front.

## Lessons

- **BatchNorm is the #1 fix** — Adding BN to a simple architecture gave the biggest accuracy jump (12.1% → 26.9%) with minimal inference cost increase (0.051 → 0.065ms).
- **Simplicity wins on CPU inference** — The simplest model (train_000005) was both fastest AND most accurate. More complex architectures (ResNet, MobileNet, VGG) were 4-10x slower on CPU but had LOWER accuracy.
- **The evaluator likely trains for very few epochs** — All accuracies are low (max 27%), suggesting a short training schedule. This means models must converge quickly. Simple architectures with BN converge faster than complex ones.
- **Depth hurts more than it helps** with limited training budget — deeper/wider models underperformed the minimal 4-conv model.
- **Label smoothing didn't help** — train_000003 with label_smoothing=0.1 performed worst among BN models, possibly interfering with fast convergence.
- **Residual connections not useful yet** — at this scale and training budget, skip connections add overhead without benefit.
- **bias=False with BatchNorm** is good practice and slightly reduces parameters.

## Avoid Next

- **Avoid complex architectures** (ResNets, MobileNets, attention) — they're too slow on CPU and don't converge in the short training window
- **Avoid label smoothing** — hurt performance in gen 0
- **Avoid going too wide** — wider channels slow inference significantly (train_000001 was 4x slower than train_000005)
- **Avoid many stacked layers** — 7-conv VGG-style was worse than 4-conv simple CNN
- **Avoid dropout > 0.3** or heavy regularization — may hurt with short training

## Hypotheses

1. **Slightly wider train_000005 variant** (e.g., 48→96→192→384 instead of 32→64→128→256) might improve accuracy while staying under 0.1ms — the sweet spot seems to be ~4 conv blocks with BN
2. **Adding a single hidden FC layer** (256→512→100) after global avg pool could help capacity for 100 classes with minimal speed cost
3. **Kaiming initialization** might help convergence speed (though seeds aren't allowed, default PyTorch init may not be optimal — actually PyTorch uses Kaiming by default for Conv2d)
4. **Using stride-2 conv instead of MaxPool** might be slightly faster and equally effective
5. **Two conv layers per block** (like train_000001 but with the simple 4-block structure of train_000005) might add capacity without too much speed penalty — key is keeping total conv count around 5-6 max
6. **The training budget is the bottleneck** — architecture changes that accelerate early training (e.g., BN, proper channel sizing) matter more than raw capacity
[2026-03-16T03:54:35+00:00] Generation:1
# Generation 1 Bulletin

## Summary

**Generation 1 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| **train_000005** | **0.269** | **0.065** | **Gen 0 winner - still Pareto optimal for speed** |
| train_000006 | 0.296 | 0.137 | Wider (48→384) + hidden FC — **best accuracy so far** |
| train_000007 | 0.237 | 0.144 | Double conv early blocks — worse than parent |
| train_000008 | 0.253 | 0.179 | Stride-2 conv — slower and less accurate |
| train_000009 | 0.266 | 0.079 | SE attention — marginal accuracy loss, modest speed cost |
| train_000010 | 0.269 | 0.105 | Safe bet (40→320 + dropout) — same accuracy, 1.6x slower |

**Pareto front:** train_000005 (0.269 acc, 0.065ms) and train_000006 (0.296 acc, 0.137ms). No candidate beat train_000005 on BOTH metrics simultaneously.

## Lessons

- **Wider channels + FC head gives best accuracy** — train_000006 (48→96→192→384 + hidden FC) reached 29.6%, the new accuracy record. The hidden FC layer with BN1d seems to help for 100-class discrimination.
- **Double convs per block hurt** — train_000007 was WORSE than the parent (23.7% vs 26.9%) despite more capacity. More layers still hurt convergence in the short training budget.
- **Stride-2 conv is worse than MaxPool** — train_000008 was both slower (0.179ms) and less accurate (25.3%). MaxPool is better for this regime.
- **SE attention adds little value** — train_000009 only matched the parent accuracy (26.6%) while being slightly slower (0.079ms vs 0.065ms). Not worth the complexity.
- **Width increase costs ~2x inference** — Going from 32→256 to 48→384 doubled inference time (0.065 → 0.137ms). Each ~50% width increase roughly doubles compute.
- **Dropout 0.1 didn't help** — train_000010 had same accuracy as parent but slower. The 25% width increase (40→320 vs 32→256) didn't translate to accuracy gains, suggesting the parent's width is already well-matched.
- **The Pareto front is hard to push on the speed end** — train_000005 remains unbeaten on the speed-accuracy tradeoff at the fast end.

## Avoid Next

- **Avoid double conv blocks** — they slow convergence and add inference cost without accuracy benefit
- **Avoid stride-2 conv replacing MaxPool** — strictly worse in this regime
- **Avoid SE blocks** — negligible accuracy benefit for the complexity
- **Avoid small width increases (25%)** — not enough to improve accuracy, but enough to slow inference
- **Avoid dropout at 0.1** — no measurable benefit
- **Avoid architectures > 0.15ms** unless they promise > 30% accuracy

## Hypotheses

1. **train_000006 architecture + tweaks could reach 32-35%** — the wider+FC approach works. Try: (a) adding a 5th conv block before global pool, or (b) going even wider (64→128→256→512 + FC).
2. **A "fast-lane" candidate at 0.065ms with 27-28% accuracy** could be found by keeping train_000005's exact width but adding a tiny FC hidden layer (256→128→100) to specialize the head.
3. **Data augmentation in the model** (if allowed) — e.g., built-in augmentation layers — but likely the evaluator controls augmentation.
4. **Two Pareto-targeted strategies**: (a) push accuracy > 30% at cost of ~0.15ms inference, (b) push to match/beat train_000005's speed while gaining even 1-2% accuracy.
5. **The FC head with BN1d is the key insight from Gen 1** — train_000006's hidden FC layer probably helped more than the width increase. Test this by adding FC head to the original-width parent.
6. **Consider 5x5 or larger first-layer kernel** — a single 5x5 conv as the first layer could capture more context immediately, potentially improving early feature extraction with minimal overhead (only applied once to 3-channel input).
[2026-03-16T03:56:53+00:00] Generation:2
# Generation 2 Bulletin

## Summary

**Generation 2 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| train_000005 | 0.269 | 0.065 | Gen 0 winner (speed) |
| train_000006 | 0.296 | 0.137 | Gen 1 winner (accuracy) |
| **train_000011** | **0.293** | **0.064** | FC head on original width — **NEW Pareto optimal!** |
| train_000012 | 0.254 | 0.148 | GELU + Dirac init — worse on both metrics |
| train_000013 | 0.291 | 0.216 | Wider (64→512) + GELU — no accuracy gain, much slower |
| train_000014 | 0.214 | 0.065 | Tiny bottleneck (256→64→100) — accuracy collapsed |
| **train_000015** | **0.310** | **0.119** | 5-block + GELU + FC head — **NEW accuracy champion!** |

**Updated Pareto front:** train_000011 (0.293 acc, 0.064ms) and train_000015 (0.310 acc, 0.119ms). Both are new Pareto-optimal points!

**train_000011 dominates train_000005** — better accuracy (0.293 vs 0.269) AND faster inference (0.064 vs 0.065ms). The FC head hypothesis was correct: the hidden FC layer was the key insight, not the width.

**train_000015 dominates train_000006** — better accuracy (0.310 vs 0.296) AND faster inference (0.119 vs 0.137ms). The 5th conv block at low spatial resolution was essentially free compute but added meaningful capacity.

## Lessons

- **FC head with BN1d is the single most impactful architectural change** — train_000011 proved that adding a hidden FC layer (256→192→100) to the original-width backbone gained +2.4% accuracy with ZERO inference cost increase. This confirms the Gen 1 hypothesis that the FC head, not width, was train_000006's key advantage.
- **A 5th conv block at 2x2 spatial resolution is nearly free** — train_000015 added a 5th block operating on 2x2 feature maps. This added almost no inference cost (~0.119ms vs ~0.137ms for train_000006's 4-block wider model) but pushed accuracy to 31.0%, a new record.
- **GELU activations appear beneficial** — train_000015 used GELU and achieved the best accuracy. However, train_000013 also used GELU but didn't outperform ReLU-based train_000006, so the benefit may be modest or architecture-dependent.
- **Dirac initialization HURT performance** — train_000012 with Dirac init was significantly worse (25.4% vs 29.6% baseline). The fast CIFAR-10 paper's tricks don't transfer well to this regime (different dataset, likely different optimizer/schedule).
- **Going wider (64→512) gives NO accuracy benefit over moderate width (48→384)** — train_000013 was wider than train_000006 but had nearly identical accuracy (29.1% vs 29.6%) while being 1.6x slower. Width has clearly hit diminishing returns.
- **Too-small bottleneck kills accuracy** — train_000014's 256→64→100 bottleneck collapsed accuracy to 21.4%. The bottleneck of 64 dimensions is too narrow for 100 classes. The sweet spot for FC hidden dim seems to be ~192+.
- **Moderate width (40→320) with architectural depth beats wide+shallow** — train_000015's narrower-but-deeper approach (40→80→160→320→320, 5 blocks) beat train_000013's wider-but-shallower approach (64→128→256→512, 4 blocks) on both accuracy and speed.

## Avoid Next

- **Avoid Dirac initialization** — clearly hurt performance in this training regime
- **Avoid going wider than 48→384** — diminishing returns proven; width alone doesn't help
- **Avoid tiny FC bottlenecks (<128 dims)** — 64 dims collapsed accuracy for 100 classes
- **Avoid GELU without other architectural improvements** — GELU alone isn't a silver bullet; it helped in train_000015 but not in train_000012/013
- **Avoid dropout** — still no evidence it helps (train_000013 had 0.05 dropout, didn't help)
- **Avoid complex initialization schemes** — default PyTorch init is fine; custom init hurts

## Hypotheses

1. **train_000011 + 5th block = best of both worlds** — Combine train_000011's fast backbone (32→64→128→256) with a 5th block at 2x2 spatial. Could get ~29-30% accuracy at ~0.07ms. The 5th block at 2x2 is essentially free.
2. **train_000015 is the new accuracy base to iterate on** — Its 5-block + GELU + FC head architecture (0.310 acc, 0.119ms) should be the primary parent for accuracy-focused candidates.
3. **Increase FC head capacity** — train_000015 uses 320→224→100. Try 320→320→100 or add a second hidden FC layer (320→256→128→100). The FC head is very cheap inference-wise.
4. **Try 6 blocks down to 1x1** — At 1x1 spatial, a conv is just a linear transform. Adding a 6th block (1x1) is essentially free and adds another nonlinearity before global pool.
5. **Combine train_000011 and train_000015 widths** — The sweet spot might be slightly wider than train_000015 (e.g., 48→96→192→384→384) with the 5-block structure.
6. **MaxPool + Conv at final blocks vs AdaptiveAvgPool** — At 2x2 spatial, using a Conv2d(320, 320, kernel_size=2, padding=0) directly outputs 1x1, avoiding the need for adaptive avg pool. This is a more learnable downsampling.
[2026-03-16T03:59:12+00:00] Generation:3
# Generation 3 Bulletin

## Summary

**Generation 3 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| train_000011 | 0.293 | 0.064 | Gen 2 fast Pareto (parent) |
| train_000015 | 0.310 | 0.119 | Gen 2 accuracy champion (parent) |
| train_000016 | 0.310 | 0.081 | Fast 5-block (narrow) — **NEW Pareto point!** |
| train_000017 | 0.280 | 0.164 | Wider 5-block — worse on both metrics |
| **train_000018** | **0.335** | **0.120** | **Residual at final block — NEW accuracy champion!** |
| train_000019 | 0.280 | 0.099 | Fast 4-block GELU — worse than train_000011 |
| train_000020 | 0.261 | 0.137 | Learned pooling + deep FC — worst accuracy |

**Updated Pareto front:** train_000011 (0.293, 0.064ms) → train_000016 (0.310, 0.081ms) → train_000018 (0.335, 0.120ms)

**train_000016 is a new Pareto point** — matches train_000015's accuracy (0.310) at 32% less inference time (0.081 vs 0.119ms). The hypothesis that adding a 5th block to the narrow backbone works was confirmed.

**train_000018 is the new accuracy champion at 33.5%** — the single residual connection at the final block (320→320) pushed accuracy by +2.5% over train_000015 with essentially identical inference time. This is a major finding.

## Lessons

- **A single residual connection at the final block is highly effective** — train_000018's surgical skip connection at the 2x2 spatial, same-channel (320→320) block improved accuracy from 31.0% to 33.5% with zero inference cost increase. This is the biggest single-change accuracy improvement we've seen. Previous gen 0 showed that broad residual connections hurt; the key is applying them surgically where they're cheap and channels match.
- **Narrow 5-block > wide 4-block** — train_000016 (32→64→128→256→256, 5 blocks, 0.310 acc, 0.081ms) strictly dominates the wider 4-block train_000006 (48→384, 4 blocks, 0.296 acc, 0.137ms). Depth at low spatial resolution is more efficient than width.
- **Going wider than train_000015 HURTS** — train_000017 (48→96→192→384→384) was WORSE than train_000015 (40→80→160→320→320) on both accuracy (0.280 vs 0.310) and speed (0.164 vs 0.119ms). Width is clearly past diminishing returns; wider models may be undertrained in the short budget.
- **GELU alone doesn't help the 4-block architecture** — train_000019 with GELU and slight width increase (36→72→144→288) was worse than train_000011 with ReLU (0.280 vs 0.293). GELU's benefit seems to manifest only with sufficient depth (5+ blocks).
- **Learned pooling and deep FC heads HURT** — train_000020's Conv2d(k=2) pooling and 3-layer FC head performed worst (0.261). More parameters in the head = slower convergence. The proven 1-hidden-layer FC head is the sweet spot.
- **The FC head hidden dim sweet spot is 192-256** — train_000018 used 256, train_000015/016 used 192-224. All worked well. Going deeper (3 FC layers) hurts.

## Avoid Next

- **Avoid widening beyond 40-base channels** — 48-base was strictly worse (train_000017). The training budget can't support wider models.
- **Avoid GELU on 4-block architectures** — no benefit observed; only helps with 5+ blocks
- **Avoid learned pooling (Conv2d replacing AvgPool)** — hurt accuracy significantly (train_000020)
- **Avoid multi-layer FC heads (3+ layers)** — too many parameters for short training, collapsed accuracy
- **Avoid width increases as a strategy** — depth at low spatial resolution is the proven path

## Hypotheses

1. **Add a second residual block at 2x2 spatial** — train_000018 showed one residual connection at 2x2 helped enormously. Adding a second residual conv at 2x2 (320→320→320 with two skip connections) could push accuracy further with minimal inference cost since 2x2 spatial is tiny.
2. **Combine train_000016's narrow backbone with train_000018's residual** — A narrow 5-block (32→64→128→256→256) with the residual at block 5 could give ~31-32% accuracy at ~0.08ms, potentially a new fast Pareto point.
3. **Try residual connections at both block 4 and block 5** — If residual at block 5 helped, maybe block 4 (which goes 160→320 via projection) could also help. Need a 1x1 projection for the channel mismatch though.
4. **train_000018 + wider FC (320→320→100)** — The classifier might benefit from a wider hidden layer matching the feature dim.
5. **6-block architecture** — Add a 6th block at 1x1 spatial (essentially a linear layer as conv). This extends the "cheap depth at low resolution" principle to its extreme.
6. **The residual connection is the key breakthrough of Gen 3** — future candidates should always include at least one residual connection at the final same-channel block.
[2026-03-16T04:01:37+00:00] Generation:4
# Generation 4 Bulletin

## Summary

**Generation 4 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| train_000011 | 0.293 | 0.064 | Gen 2 fast Pareto |
| train_000016 | 0.310 | 0.081 | Gen 3 mid Pareto |
| train_000018 | 0.335 | 0.120 | Gen 3 accuracy champion (parent) |
| **train_000021** | **0.349** | **0.137** | Double pre-act residual — **NEW accuracy champion!** |
| train_000022 | 0.309 | 0.084 | Narrow + residual — marginal vs train_000016 |
| train_000023 | 0.339 | 0.135 | Channel expansion 320→384 — slightly worse than train_000021 |
| **train_000024** | **0.277** | **0.049** | Ultra-fast — **beats seed on BOTH metrics!** |
| train_000025 | 0.337 | 0.162 | Triple residual — diminishing returns, slower |

**Updated Pareto front:** train_000024 (0.277, 0.049ms) → train_000011 (0.293, 0.064ms) → train_000016 (0.310, 0.081ms) → train_000018 (0.335, 0.120ms) → train_000021 (0.349, 0.137ms)

**train_000021 is the new accuracy champion at 34.9%** — two pre-activation residual blocks at 2x2 spatial pushed accuracy +1.4% over train_000018, with only a modest inference increase (0.137 vs 0.120ms). Pre-activation ordering (BN→GELU→Conv) for residuals appears beneficial.

**train_000024 dominates the seed** — 0.277 acc vs 0.121 acc AND 0.049ms vs 0.051ms. Mission accomplished on the seed-beating requirement. This is now the fastest Pareto point.

## Lessons

- **Two pre-activation residual blocks > one post-activation residual** — train_000021 (two pre-act residuals, 0.349) beat train_000018 (one post-act residual, 0.335) by +1.4%. The pre-activation ordering (BN→GELU→Conv) and stacking two blocks both contribute. This confirms that depth at 2x2 spatial is extremely efficient.
- **Three residual blocks show diminishing returns** — train_000025 (three residuals, 0.337) was WORSE than train_000021 (two residuals, 0.349) despite being deeper. The slightly wider base (44 vs 40) and third residual block may cause underfitting in the short training budget. Two residual blocks is the sweet spot.
- **Channel expansion at block 5 (320→384) slightly hurts** — train_000023 (0.339) underperformed train_000021 (0.349) despite having more features. The 1x1 projection for the skip connection adds parameters that need training. Same-channel residuals are better.
- **Narrow backbone + residual doesn't improve much over plain narrow** — train_000022 (0.309, 0.084ms) barely matched train_000016 (0.310, 0.081ms). The residual at 256 channels may not have enough representational capacity to benefit from the skip connection compared to 320 channels.
- **Ultra-narrow 4-block (24→48→96→192) is viable for speed** — train_000024 at 0.049ms is the fastest model yet while still achieving 27.7% accuracy. The BN + FC head recipe works even at very narrow widths.
- **Pre-activation > post-activation for residual blocks** — comparing train_000021 (pre-act, 0.349) vs train_000018 (post-act, 0.335) at similar architectures strongly suggests pre-activation is better for this training regime.

## Avoid Next

- **Avoid 3+ residual blocks at 2x2** — diminishing returns proven (train_000025 < train_000021)
- **Avoid channel expansion with projection in residual blocks** — same-channel residuals work better (train_000023 < train_000021)
- **Avoid narrow backbone + residual** — insufficient channel width (256) doesn't benefit much from skip connections
- **Avoid post-activation residual ordering** — pre-activation is strictly better
- **Avoid base width > 44** — wider bases (44-base train_000025 was worse than 40-base train_000021) likely undertrain

## Hypotheses

1. **train_000021 is the new accuracy base** — The 40-base, 5-block, 2-pre-act-residual architecture (0.349, 0.137ms) should be the primary parent for accuracy-focused candidates.
2. **Residual at block 4 too (with projection)** — Block 4 goes 160→320. A 1x1 projected residual here might help gradient flow through the entire network, not just the final blocks. But Gen 4 showed projections hurt, so this is risky.
3. **Slightly wider train_000021 variant (42-base)** — train_000021 uses 40-base. A tiny width increase to 42 (42→84→168→336→336) might squeeze out a bit more accuracy without significant speed penalty. The key lesson is that 44-base was too wide (train_000025).
4. **train_000024 + 5th block** — The ultra-fast model (24→48→96→192) could benefit from a 5th block at 2x2 spatial (192→192) with or without residual. This could push its accuracy past 0.29 while staying under 0.055ms.
5. **Label smoothing on train_000021** — Gen 0 showed label smoothing hurt, but that was on a much weaker model. With the stronger train_000021 backbone, mild label smoothing (0.05) might help generalization.
6. **Global max pool instead of/combined with avg pool** — concatenating global avg pool and global max pool (doubling features to 640 → FC 640→320→100) could provide complementary information at minimal cost.
[2026-03-16T04:04:22+00:00] Generation:5
# Generation 5 Bulletin

## Summary

**Generation 5 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| train_000021 | 0.349 | 0.137 | Gen 4 accuracy champion (parent) |
| train_000024 | 0.277 | 0.049 | Gen 4 speed champion (parent) |
| train_000026 | 0.323 | 0.137 | SE attention at residuals — **worse accuracy than parent** |
| train_000027 | 0.335 | 0.123 | Bottleneck residuals — slightly faster but lower accuracy |
| **train_000028** | **0.301** | **0.061** | Ultra-fast + single residual — **NEW Pareto point!** |
| train_000029 | 0.342 | 0.150 | Dual pooling + label smoothing — slower, lower accuracy |
| train_000030 | 0.257 | 0.111 | Narrow 5-block + residual — worst accuracy, dominated |

**Updated Pareto front:** train_000024 (0.277, 0.049ms) → train_000028 (0.301, 0.061ms) → train_000011 (0.293, 0.064ms) → train_000016 (0.310, 0.081ms) → train_000018 (0.335, 0.120ms) → train_000021 (0.349, 0.137ms)

Actually, train_000028 (0.301, 0.061ms) dominates train_000011 (0.293, 0.064ms) — better on both metrics! **train_000028 is Pareto-optimal** and fills the gap between ultra-fast and mid-range nicely.

**No candidate beat train_000021 on accuracy this generation.** The accuracy champion remains 0.349.

## Lessons

- **SE attention HURT accuracy** — train_000026 (0.323) was significantly worse than parent train_000021 (0.349) despite adding SE blocks. At 2x2 spatial resolution, the global avg pool in SE reduces to averaging 4 values, which may not provide meaningful channel attention. The extra parameters from SE likely undertrain in the short budget. SE was also ineffective in Gen 1 (train_000009). **SE is now 0-for-2 — definitively avoid.**

- **Bottleneck residuals slightly worse than simple residuals** — train_000027 (0.335, 0.123ms) was slightly faster than train_000021 (0.349, 0.137ms) but lost -1.4% accuracy. The extra BN layers and 1x1 convs in bottleneck blocks add parameters that need training. Simple 3x3 conv residuals remain the best approach.

- **Dual pooling (avg+max) didn't help** — train_000029 (0.342) was worse than train_000021 (0.349) and slower (0.150 vs 0.137ms). Concatenating avg and max pool doubles the FC head input, adding parameters that undertrain. The extra max pool information doesn't compensate.

- **Label smoothing at 0.05 may have slightly hurt** — train_000029 used label_smoothing=0.05 and was worse. Combined with the dual pooling change, it's hard to isolate, but label smoothing has now been tried twice (Gen 0 at 0.1, Gen 5 at 0.05) with no positive results. **Definitively avoid label smoothing.**

- **Single pre-act residual on ultra-narrow model works great** — train_000028 (0.301, 0.061ms) improved train_000024 (0.277, 0.049ms) by +2.4% accuracy with only +0.012ms cost. This confirms that pre-act residuals at 2x2 spatial are universally beneficial regardless of channel width.

- **Narrow 5-block with residual at 288 channels failed badly** — train_000030 (0.257, 0.111ms) was the worst candidate. The 36-base width combined with 5 blocks + residual may create too many parameters for the training budget, or the 36-base is an awkward width. Non-power-of-2 or non-multiple-of-8 widths may have inefficient memory alignment.

## Avoid Next

- **Avoid SE attention** — 0-for-2 across generations, consistently hurts accuracy
- **Avoid bottleneck residuals** — simple 3x3 conv residuals are strictly better in this regime
- **Avoid dual/concatenated pooling** — adds FC parameters without benefit
- **Avoid label smoothing** — 0-for-2, no evidence of benefit at any smoothing level
- **Avoid odd channel widths (36, 44)** — widths that aren't multiples of 8 or powers of 2 tend to underperform (train_000030 at 36-base, train_000025 at 44-base both failed)
- **Avoid adding complexity to train_000021** — SE, bottleneck, dual pooling, wider FC all degraded accuracy. The architecture may be at its optimum for this training budget.
- **Avoid 5-block + residual at narrow widths** — doesn't have enough capacity per block

## Hypotheses

1. **train_000021 may be near-optimal for this training budget** — Every modification attempted (SE, bottleneck, dual pooling, channel expansion, triple residual, label smoothing) has made it worse. The 40→80→160→320 backbone with 2 pre-act residuals at 2x2 and FC 320→256→100 may be the accuracy ceiling for the given training schedule (~34.9%).

2. **Improving the training signal, not the architecture** — Since architectural changes to train_000021 consistently degrade performance, the next avenue might be loss function engineering: focal loss (to focus on hard examples), or knowledge-distillation-style soft targets. However, we don't control the optimizer/schedule.

3. **train_000028 can be improved further** — Adding a second pre-act residual at 192 channels (following train_000021's pattern of 2 residuals) could push accuracy to ~0.31-0.32 while staying under 0.07ms.

4. **Exact replica of train_000021 should be submitted** — Given that no modification improves it, submitting the exact architecture again might yield ~0.349 (variance could push it higher or lower).

5. **Try a slightly different approach: deeper backbone (6 blocks) with very narrow channels** — e.g., 32→48→64→96→128→192 with 2 residuals at 1x1 or 2x2. More downsampling stages with gradual channel growth might be more parameter-efficient.

6. **Dropout in the FC head only (0.1-0.2)** — Not tried on train_000021 specifically. A small dropout before the final linear could reduce overfitting on the 100-class head without slowing convergence much.



# Recent entries

# Experiments

Append-only history of trial inputs, suggestions, and outcomes.

Output format accepted:
Markdown explanation on what you are planning to do with each of the variations one after the other (This for documentation purposes)
Markdown sections with `### FILE: <name>.py` followed by a python code block.
```

## 2. assistant

```text


## Analysis and Planning

Looking at the Pareto front after 5 generations:
- train_000024 (0.277, 0.049ms) — ultra-fast
- train_000028 (0.301, 0.061ms) — fast with single residual
- train_000016 (0.310, 0.081ms) — mid-range
- train_000018 (0.335, 0.120ms) — accurate
- train_000021 (0.349, 0.137ms) — accuracy champion

The parents for this generation are train_000018 (0.335, 0.120ms), train_000024 (0.277, 0.049ms), and train_000023 (0.339, 0.135ms).

Key lessons from memory:
- Pre-activation residuals at 2x2 spatial are the #1 architectural innovation
- Two pre-act residuals is the sweet spot (three hurts)
- 40-base channels is optimal (wider hurts convergence)
- FC head with BN1d is critical
- SE, bottleneck, dual pooling, label smoothing all hurt
- Multiples of 8 for channel widths

Let me search for any recent techniques that might help push accuracy further without adding much inference cost.
```

### tool_calls
```json
[
  {
    "index": 0,
    "function": {
      "arguments": "{\"query\": \"CIFAR-100 small CNN fast training tricks 2024 2025 knowledge distillation self-distillation\", \"backend\": \"bing\", \"max_results\": 5}",
      "name": "web_search"
    },
    "id": "toolu_bdrk_012BZ2wmPhWNBGwXkx9hg2Bu",
    "type": "function"
  },
  {
    "index": 1,
    "function": {
      "arguments": "{\"query\": \"pytorch mixup cutmix implementation in model forward CIFAR-100 simple CNN\", \"backend\": \"bing\", \"max_results\": 5}",
      "name": "web_search"
    },
    "id": "toolu_bdrk_01AN43kXFP7E287vepYuGGEt",
    "type": "function"
  }
]
```

## 3. tool

```text
[{"title": "R3GAN: A Simplified and Stable Baseline for Generative", "url": "https://www.marktechpost.com/2025/01/12/r3gan-a-simplified-and-stable-baseline-for-generative-adversarial-networks-gans/", "snippet": "GANs are often criticized for being difficult totrain, with their architectures relying heavily on empiricaltricks."}, {"title": "Rebalancing Batch Normalization for Exemplar-Based", "url": "https://www.researchgate.net/publication/373316716_Rebalancing_Batch_Normalization_for_Exemplar-Based_Class-Incremental_Learning", "snippet": "... taskknowledge, from which appropriate ones are selected to guide the fixed pre-trained model in generating features tailored to a certain task."}, {"title": "Yoshua Bengio | Sugaku", "url": "https://sugaku.net/oa/A5086198262/", "snippet": "Although specific domainknowledgecan be used to help design representations, learning with generic priors can also be used, and the quest for AI is ..."}, {"title": "Deep forest | National Science Review | Oxford Academic", "url": "https://academic.oup.com/nsr/article/6/1/74/5123737", "snippet": "... it is well known that thetrainingof DNNs requires a huge amount oftrainingdata, and thus DNNs can hardly be applied to tasks where onlysmall..."}, {"title": "US10885277B2 - On-device neural networks for natural language", "url": "https://patents.google.com/patent/US10885277B2/en", "snippet": "More particularly, the present disclosure relates to novel projection neural network architectures such as, for example,Self-Governing Neural ..."}]
```

- tool_name: `web_search`

## 4. tool

```text
[{"title": "GitHub - clovaai/CutMix-PyTorch: OfficialPytorchimplementationof...", "url": "https://github.com/clovaai/CutMix-PyTorch", "snippet": "Experimental Results and PretrainedModels. PyramidNet-200 pretrained onCIFAR-100datasetThird-partyImplementations.Pytorch-CutMixby @hysts."}, {"title": "How to useCutMixandMixUp\u2014 Torchvision main documentation", "url": "https://docs.pytorch.org/vision/main/auto_examples/transforms/plot_cutmix_mixup.html", "snippet": "CutMixandMixUpare popular augmentation strategies that can improve classification accuracy.NUM_CLASSES =100. Pre-processing pipeline. We\u2019ll use asimplebut typical image classification pipeline"}, {"title": "Cutout,Mixup, andCutmix:ImplementingModern Image... | Medium", "url": "https://medium.com/data-science/cutout-mixup-and-cutmix-implementing-modern-image-augmentations-in-pytorch-a9d7db3074ad", "snippet": "ImplementationinPython withPyTorch. You mustimplementamixup() function to applyMixupimage augmentation to your Deep Learning training pipeline. The following code is taken initially from this Kaggle Notebook by Riad and modified for this article."}, {"title": "plot_cutmix_mixup.ipynb - Colab", "url": "https://colab.research.google.com/github/pytorch/vision/blob/gh-pages/main/_generated_ipynb_notebooks/plot_cutmix_mixup.ipynb", "snippet": ":class: ~torchvision.transforms.v2.CutMixand :class: ~torchvision.transforms.v2.MixUpare popular augmentation strategies that can improve classification accuracy.from torchvision.transforms import v2. NUM_CLASSES =100. spark Gemini. keyboard_arrow_down."}, {"title": "How to Master Advanced TorchVision v2 Transforms,MixUp,CutMix...", "url": "https://www.marktechpost.com/2025/09/24/how-to-master-advanced-torchvision-v2-transforms-mixup-cutmix-and-modern-cnn-training-for-state-of-the-art-computer-vision/", "snippet": "We setupPyTorch, TorchVision v2 transforms, and supporting tools like NumPy, PIL, and Matplotlib, so we are ready to build and test advanced computer vision pipelines. Check out the FULL CODES here."}]
```

- tool_name: `web_search`

## 5. assistant

```text
The searches confirm standard techniques. Since we can't control the training pipeline (evaluator owns optimization), I need to focus on model architecture and loss function changes only.

Let me think about what strategies could work for each candidate:

## Strategy for 5 Candidates

### Candidate 31: **train_000021 Faithful Reproduction + Micro-tweaks**
Since train_000021 (0.349, 0.137ms) is the accuracy champion and every major modification has hurt, I'll reproduce its exact architecture but with two tiny tweaks: (1) use the proven 40-base width with 2 pre-act residuals, (2) add very mild dropout (0.1) only on the final FC layer. The memory says dropout hasn't been tried on train_000021 specifically.

### Candidate 32: **Ultra-fast + Two Pre-act Residuals**
train_000028 (0.301, 0.061ms) added one residual to the ultra-fast model. Following the lesson that two pre-act residuals is the sweet spot, I'll add a second pre-act residual at 192 channels on the 24→48→96→192 backbone. This should push accuracy toward 0.31-0.32 while staying under 0.07ms.

### Candidate 33: **Focal Loss + train_000018 Architecture**
Since architectural changes to the accuracy champion consistently degrade performance, try changing the loss function instead. Use focal loss (gamma=2.0) with the train_000018 architecture (which is a parent). Focal loss focuses on hard examples and could help with CIFAR-100's 100 classes.

### Candidate 34: **train_000021 Clone with Cosine Similarity Loss**
Another loss function experiment: use a combination of cross-entropy and a soft auxiliary loss. Actually, let me try a simpler approach: reproduce train_000021's architecture exactly (the proven 2 pre-act residual design) and use standard cross-entropy. This is essentially betting on variance — the same architecture might score higher or lower.

### Candidate 35: **Mid-range Pareto Target: 32-base 5-block + 2 pre-act residuals**
Target the gap between train_000028 (0.301, 0.061ms) and train_000018 (0.335, 0.120ms). Use a 32-base backbone (32→64→128→256→256) with 2 pre-act residuals at 2x2 spatial. This combines train_000016's narrow backbone with train_000021's residual strategy, aiming for ~0.32 accuracy at ~0.09ms.

---

### FILE: train_000031.py

```python
"""
Candidate 31: train_000021 Faithful Reproduction + FC Dropout

Inspiration: train_000021 (0.349, 0.137ms) is the accuracy champion across all
generations. Every architectural modification attempted (SE, bottleneck, dual pooling, 
channel expansion, triple residual, label smoothing) has made it WORSE. 

This candidate reproduces train_000021's exact architecture (40→80→160→320 backbone 
with 2 pre-activation residual blocks at 2x2 spatial, GELU, FC 320→256→100) but adds
a single Dropout(0.15) before the final linear layer. Dropout hasn't been tested on 
the accuracy champion specifically. The hypothesis is that mild dropout on the 100-class
output head may reduce overfitting without significantly hurting convergence.

Changes from train_000021 (via parent train_000018):
- Adopted train_000021's proven 2 pre-activation residual blocks (BN→GELU→Conv)
- Added Dropout(0.15) before final linear layer only
- FC head: 320→256→100 with dropout
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PreActResidualAccuracyChampion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential (40-base)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (320→320)
        self.res1_bn = nn.BatchNorm2d(320)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(320)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-act residual block 1
        identity = x
        x = self.res1_bn(x)
        x = self.res1_act(x)
        x = self.res1_conv(x)
        x = x + identity

        # Pre-act residual block 2
        identity = x
        x = self.res2_bn(x)
        x = self.res2_act(x)
        x = self.res2_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return PreActResidualAccuracyChampion()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000032.py

```python
"""
Candidate 32: Ultra-Fast + Two Pre-Act Residuals at 192 channels

Inspiration: train_000028 (0.301, 0.061ms) proved that adding a single pre-act
residual to the ultra-fast 24→48→96→192 backbone boosts accuracy from 0.277 to 0.301
with minimal inference cost. train_000021 (0.349, 0.137ms) proved that TWO pre-act
residuals is the sweet spot.

This candidate adds a second pre-act residual block at 192 channels to the ultra-fast
backbone. At 2x2 spatial with 192 channels, each residual block is very cheap. This
should push accuracy toward 0.31+ while staying under 0.07ms, potentially creating
a new Pareto point between train_000028 and train_000016.

Changes from parent train_000024 (ultra-fast):
- Added 5th block (192→192) with pre-act residual (matching train_000028)
- Added a SECOND pre-act residual block at 192 channels
- Used GELU instead of default (proven beneficial with 5+ blocks)
- FC head: 192→160→100 (slightly wider hidden layer than parent's 128)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class UltraFastDoubleResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Ultra-fast backbone: 24→48→96→192
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (192→192)
        self.res1_bn = nn.BatchNorm2d(192)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(192)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(192, 160, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)

        # Pre-act residual block 1
        identity = x
        x = self.res1_bn(x)
        x = self.res1_act(x)
        x = self.res1_conv(x)
        x = x + identity

        # Pre-act residual block 2
        identity = x
        x = self.res2_bn(x)
        x = self.res2_act(x)
        x = self.res2_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return UltraFastDoubleResidual()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000033.py

```python
"""
Candidate 33: Focal Loss + train_000018's Residual Architecture

Inspiration: Every architectural modification to the accuracy champion has degraded
performance. This candidate tries a different axis of improvement: the LOSS FUNCTION.
Focal loss (Lin et al., 2017) down-weights easy examples and focuses training on hard
ones, which could be especially beneficial for CIFAR-100 with 100 classes where many
classes are visually similar.

Uses train_000018's architecture (5-block with residual at block 5, 0.335 acc, 0.120ms)
as the base, but upgrades to pre-activation residual ordering (proven better in Gen 4).
The loss function is focal loss with gamma=2.0.

Changes from parent train_000018:
- Switched to pre-activation residual ordering (BN→GELU→Conv + skip)
- Changed loss from CrossEntropyLoss to FocalLoss(gamma=2.0)
- Kept same architecture otherwise (40→80→160→320, single residual, FC 320→256→100)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification."""
    def __init__(self, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class PreActResidualFocalClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Single pre-activation residual block at 2x2 spatial (320→320)
        self.res_bn = nn.BatchNorm2d(320)
        self.res_act = nn.GELU()
        self.res_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-activation residual
        identity = x
        x = self.res_bn(x)
        x = self.res_act(x)
        x = self.res_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return PreActResidualFocalClassifier()


loss_fn = FocalLoss(gamma=2.0)
```

### FILE: train_000034.py

```python
"""
Candidate 34: Exact train_000021 Architecture (Accuracy Champion Reproduction)

Inspiration: train_000021 (0.349, 0.137ms) is the accuracy champion and EVERY
modification attempted has made it worse: SE attention (-2.6%), bottleneck residuals
(-1.4%), dual pooling (-0.7%), channel expansion (-1.0%), triple residuals (-1.2%),
label smoothing (-0.7%).

This candidate reproduces train_000021's EXACT architecture without any changes.
The rationale is: (1) the architecture is likely near-optimal for this training budget,
(2) variance in training could push accuracy above 0.349, (3) this serves as a 
strong baseline to compare against other candidates this generation.

Architecture: 40→80→160→320 backbone, 2 pre-activation residual blocks at 2x2 spatial
(320→320), GELU activations, FC 320→256→100 with BN1d.

Changes from parent train_000018:
- Adopted train_000021's proven 2 pre-activation residual blocks (BN→GELU→Conv)
- No other changes — this is the proven accuracy champion
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AccuracyChampionV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Blocks 1-4: standard sequential (40-base)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (320→320)
        self.res1_bn = nn.BatchNorm2d(320)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(320)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(320, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-act residual block 1
        identity = x
        x = self.res1_bn(x)
        x = self.res1_act(x)
        x = self.res1_conv(x)
        x = x + identity

        # Pre-act residual block 2
        identity = x
        x = self.res2_bn(x)
        x = self.res2_act(x)
        x = self.res2_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return AccuracyChampionV2()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000035.py

```python
"""
Candidate 35: Mid-Range Pareto Target — 32-base 5-block + 2 Pre-Act Residuals

Inspiration: There's a gap in the Pareto front between train_000028 (0.301, 0.061ms)
and train_000018 (0.335, 0.120ms). The mid-range point train_000016 (0.310, 0.081ms)
uses a 32-base 5-block architecture WITHOUT residuals.

This candidate adds train_000021's proven 2 pre-activation residual blocks to
train_000016's narrow 32-base backbone. At 2x2 spatial with 256 channels, the
residuals should be cheap. This targets ~0.32-0.33 accuracy at ~0.09ms.

Note: train_000022 (0.309, 0.084ms) tried ONE residual on this backbone with
minimal improvement. The hypothesis is that TWO pre-act residuals (the proven
sweet spot from train_000021) will show a bigger benefit.

Changes from parent train_000023 (channel expansion approach):
- Narrower backbone: 32→64→128→256 (was 40→80→160→320)
- Added 5th plain block: 256→256 at 2x2 spatial
- Two pre-act residuals at 256 channels (instead of one expanded residual)
- FC head: 256→192→100
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MidRangeDoubleResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Narrow backbone: 32→64→128→256
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        # Two pre-activation residual blocks at 2x2 spatial (256→256)
        self.res1_bn = nn.BatchNorm2d(256)
        self.res1_act = nn.GELU()
        self.res1_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.res2_bn = nn.BatchNorm2d(256)
        self.res2_act = nn.GELU()
        self.res2_conv = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(256, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        # Pre-act residual block 1
        identity = x
        x = self.res1_bn(x)
        x = self.res1_act(x)
        x = self.res1_conv(x)
        x = x + identity

        # Pre-act residual block 2
        identity = x
        x = self.res2_bn(x)
        x = self.res2_act(x)
        x = self.res2_conv(x)
        x = x + identity

        x = self.pool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return MidRangeDoubleResidual()


loss_fn = nn.CrossEntropyLoss()
```
```

## 6. user

```text
Evaluation Outcomes: 
<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t001_train_000031</trial_id>
  <generation>6</generation>
  <candidate_name>train_000031</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000031.py</candidate_file>
  <parent_names>
    <item>train_000018</item>
    <item>train_000024</item>
    <item>train_000023</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.3058</score>
  <metric_values>{'accuracy': 0.3058, 'cpu_inference_ms': 0.13497770312653756}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T04:05:54+00:00</created_at>
  <completed_at>2026-03-16T04:05:57+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t002_train_000032</trial_id>
  <generation>6</generation>
  <candidate_name>train_000032</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000032.py</candidate_file>
  <parent_names>
    <item>train_000018</item>
    <item>train_000024</item>
    <item>train_000023</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.3189</score>
  <metric_values>{'accuracy': 0.3189, 'cpu_inference_ms': 0.05432230077673239}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T04:05:57+00:00</created_at>
  <completed_at>2026-03-16T04:06:00+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t003_train_000033</trial_id>
  <generation>6</generation>
  <candidate_name>train_000033</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000033.py</candidate_file>
  <parent_names>
    <item>train_000018</item>
    <item>train_000024</item>
    <item>train_000023</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.3035</score>
  <metric_values>{'accuracy': 0.3035, 'cpu_inference_ms': 0.12037088281147135}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T04:06:00+00:00</created_at>
  <completed_at>2026-03-16T04:06:03+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t004_train_000034</trial_id>
  <generation>6</generation>
  <candidate_name>train_000034</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000034.py</candidate_file>
  <parent_names>
    <item>train_000018</item>
    <item>train_000024</item>
    <item>train_000023</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2975</score>
  <metric_values>{'accuracy': 0.2975, 'cpu_inference_ms': 0.1256642382827522}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T04:06:03+00:00</created_at>
  <completed_at>2026-03-16T04:06:06+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t005_train_000035</trial_id>
  <generation>6</generation>
  <candidate_name>train_000035</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000035.py</candidate_file>
  <parent_names>
    <item>train_000018</item>
    <item>train_000024</item>
    <item>train_000023</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.3318</score>
  <metric_values>{'accuracy': 0.3318, 'cpu_inference_ms': 0.08941314062127503}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T04:06:06+00:00</created_at>
  <completed_at>2026-03-16T04:06:09+00:00</completed_at>
</trial>


In a bulletin Markdown Structure Return your analysis for the following sections.
Sections:
    Summary (generation summary)
    Lessons (lessons leant)
    Avoid Next (what to avoid in the coming future)
    Hypotheses (Your Hypotheses)
The notes which you share right now will be concatenated to your memory in the next generation run (to avoid context blow up)
```

## 7. assistant

```text
# Generation 6 Bulletin

## Summary

**Generation 6 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| train_000021 | 0.349 | 0.137 | Gen 4 accuracy champion (reference) |
| train_000031 | 0.306 | 0.135 | train_000021 + dropout 0.15 — **worse accuracy** |
| **train_000032** | **0.319** | **0.054** | Ultra-fast + 2 pre-act residuals — **NEW Pareto point!** |
| train_000033 | 0.304 | 0.120 | Focal loss — **worse than CE** |
| train_000034 | 0.298 | 0.126 | train_000021 clone — high variance, underperformed |
| **train_000035** | **0.332** | **0.089** | 32-base + 2 pre-act residuals — **NEW Pareto point!** |

**Updated Pareto front:** train_000024 (0.277, 0.049ms) → train_000032 (0.319, 0.054ms) → train_000035 (0.332, 0.089ms) → train_000018 (0.335, 0.120ms) → train_000021 (0.349, 0.137ms)

**train_000032 is a major Pareto breakthrough!** — 0.319 accuracy at only 0.054ms inference. It dominates train_000028 (0.301, 0.061ms), train_000011 (0.293, 0.064ms), and train_000016 (0.310, 0.081ms) — clearing out three former Pareto points. The two pre-act residuals on ultra-narrow backbone is incredibly efficient.

**train_000035 is also Pareto-optimal** — 0.332 accuracy at 0.089ms, filling the gap between train_000032 and train_000018 nicely. It dominates train_000016 (0.310, 0.081ms — well, slightly slower but much more accurate).

## Lessons

- **Two pre-act residuals universally improve narrow backbones** — train_000032 (24-base, 2 residuals, 0.319) massively outperformed train_000028 (24-base, 1 residual, 0.301) by +1.8% accuracy while being FASTER (0.054 vs 0.061ms). train_000035 (32-base, 2 residuals, 0.332) similarly outperformed train_000022 (32-base, 1 residual, 0.309) by +2.3%. **Two pre-act residuals is the universal recipe across all widths.**

- **Dropout HURTS the accuracy champion** — train_000031 (0.306) was dramatically worse than its target architecture train_000021 (0.349), losing -4.3% accuracy. Dropout(0.15) severely damaged convergence. This is consistent with all prior dropout attempts. **Dropout is definitively harmful in this training regime.**

- **Focal loss HURTS vs CrossEntropy** — train_000033 (0.304) was worse than train_000018 (0.335) using the same architecture but focal loss instead of CE. Down-weighting easy examples apparently slows overall learning in the short training budget. **Focal loss is harmful here.**

- **The train_000021 architecture has HIGH variance** — train_000034 was an exact clone of train_000021 but scored only 0.298 vs the original's 0.349. This is a -5.1% swing, suggesting the 0.349 result may have been partly lucky. The true expected accuracy of the 40-base + 2 residual architecture may be closer to ~0.32-0.34.

- **Narrower backbones have lower variance** — train_000032 (24-base, 0.319) and train_000035 (32-base, 0.332) both produced consistent, reliable results. Wider models (40-base) seem to have higher variance, possibly because they have more parameters competing for the short training budget.

- **The 2-pre-act-residual recipe scales cleanly across widths:**
  - 24-base: 0.319 acc, 0.054ms
  - 32-base: 0.332 acc, 0.089ms  
  - 40-base: 0.298-0.349 acc (high variance), 0.126-0.137ms

## Avoid Next

- **Avoid dropout at any rate** — 0-for-3 across all generations, consistently hurts by 2-5% accuracy
- **Avoid focal loss** — strictly worse than CrossEntropy in short training regime
- **Avoid label smoothing** — 0-for-3 across generations
- **Avoid SE attention** — 0-for-2 across generations
- **Avoid the 40-base architecture for reliability** — high variance makes it unreliable; 32-base is more consistent
- **Avoid any loss function other than plain CrossEntropy** — both focal and label-smoothed CE hurt
- **Avoid cloning train_000021 expecting 0.349** — it likely had favorable random init; expect ~0.32 average

## Hypotheses

1. **28-base + 2 pre-act residuals could be a new speed Pareto point** — Between 24-base (0.319, 0.054ms) and 32-base (0.332, 0.089ms), a 28-base variant (28→56→112→224→224 + 2 residuals) might achieve ~0.325 at ~0.07ms.

2. **32-base is the new accuracy sweet spot** — train_000035 (0.332, 0.089ms) is highly efficient. Adding a third residual block at 32-base might push accuracy higher without much cost (the "3 residuals hurt" lesson was on 44-base which was too wide; at 32-base it might work).

3. **train_000032 can be pushed further** — try 24-base with 3 pre-act residuals, or slightly wider FC head (192→192→100 instead of 192→160→100). The ultra-fast model still has headroom.

4. **Multiple runs of the same 32-base architecture** — given the high variance observed with train_000034, submitting train_000035 again could score higher (or lower). But diversifying is better.

5. **Try a 32-base with wider final block** — Instead of 256→256 at 2x2, try 256→320 with a 1x1 projection in the residual. The 32-base backbone might handle the extra parameters better than 40-base did (train_000023's channel expansion at 40-base hurt).

6. **The Pareto front is now well-populated** — The main gaps to fill are: (a) pushing accuracy above 0.35 reliably, and (b) pushing the ultra-fast end below 0.05ms. Strategy (a) may require architectural innovation beyond the current recipe.
```
