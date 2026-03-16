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
Parent train_000023, metrics={accuracy=0.2246, cpu_inference_ms=0.0725389648437158}, status=success
```python
"""
Pure-convolution balanced model with low-resolution residual bottleneck refinement.

Inspiration:
- Parent train_000019's strong dense-conv backbone and low-res refinement idea.
- Parent train_000014's lesson that simple dense kernels are CPU-friendly.

Changes added here:
- Uses a slightly reallocated channel pyramid for stronger 8x8/4x4 representation.
- Adds a residual bottleneck block at 4x4 to increase nonlinearity without large spatial cost.
- Keeps a plain GAP + linear classifier for optimization stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr3(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class BottleneckRefine(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ConvBalancedCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr3(3, 32, 1),      # 32x32
            cbr3(32, 64, 2),     # 16x16
            cbr3(64, 104, 2),    # 8x8
            cbr3(104, 136, 2),   # 4x4
        )
        self.refine = BottleneckRefine(channels=136, hidden=104)
        self.tail = cbr3(136, 160, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(160, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ConvBalancedCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)
```
Parent train_000001, metrics={accuracy=0.1083, cpu_inference_ms=0.014766011718680971}, status=success
```python
"""
Fast baseline-inspired CNN.

Inspiration:
- Parent model's plain Conv-ReLU pyramid (kept for CPU-friendly inference).
- Lightweight CIFAR-style classifiers that downsample early to reduce FLOPs.

Changes vs parent:
- Fewer channels and one extra downsampling stage to cut CPU cost.
- Kept architecture very simple (no normalization) for minimal inference overhead.
- Uses mild label smoothing to improve generalization without changing training loop assumptions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FastTinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(96, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


def build_model() -> nn.Module:
    return FastTinyCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
```
Parent train_000021, metrics={accuracy=0.263, cpu_inference_ms=0.08807841796887317}, status=success
```python
"""
Compact 4x4-token Mixer-CNN hybrid aimed at improving the accuracy/latency tradeoff.

Inspiration:
- Parent train_000020's strong tiny MLP-Mixer head at 4x4 tokens.
- Parent train_000019's lesson that low-resolution refinement is cheap and useful.

Changes added here:
- Adds a lightweight residual 3x3 refinement on the 4x4 feature map before token mixing.
- Uses two compact mixer blocks with bottlenecked token mixing (16 -> 24 -> 16) to increase
  global interaction capacity at limited cost.
- Keeps a moderate embedding width to avoid large latency regressions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def cbr(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ResidualRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)   # [B, C, T]
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class CompactRefinedMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 36, 1),      # 32x32
            cbr(36, 60, 2),     # 16x16
            cbr(60, 84, 2),     # 8x8
            cbr(84, dim, 2),    # 4x4
        )
        self.refine = ResidualRefine(dim)
        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=192),
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = x.flatten(2).transpose(1, 2)   # [B, 16, C]
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model() -> nn.Module:
    return CompactRefinedMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)
```

Metrics to optimize:
- accuracy (maximize): Accuracy on CIFAR-100
- cpu_inference_ms (minimize): CPU inference milliseconds per sample

If seed code is present in parents, make it your absolute importance to atleast get one candidate which outperforms it all metrics

For the given parent snippets, propose candidates that improve the objective tradeoff profile.

Memory:
# Rolling lessons

[2026-03-16T01:56:20+00:00] Generation:0
## Summary (generation summary)
- **Overall:** 4/5 candidates significantly improved **accuracy** over seed (0.1201), but most paid substantial **CPU latency** cost.
- **Best accuracy:** `train_000005` at **0.2103 acc**, **0.1345 ms** (accuracy winner, latency slower than seed).
- **Best speed:** `train_000001` at **0.0148 ms**, but **0.1083 acc** (faster than seed but worse accuracy).
- **Best balanced (practical):** `train_000005` appears strongest tradeoff among high-accuracy variants; `train_000004` is mid-point (0.1631 acc, 0.1160 ms).
- **Pareto intuition vs seed (0.1201, 0.0551 ms):**
  - `train_000001`: dominates on speed only, loses on accuracy.
  - `train_000005`: dominates on accuracy only, loses on speed.
  - No candidate clearly dominates seed on both metrics this round.

## Lessons (lessons learnt)
- **Depth/normalization helped accuracy a lot** on CIFAR-100 (plain tiny model underfit).
- **Depthwise/mobile-style blocks were CPU-unfriendly** in this environment despite good accuracy gains.
- **Transformer tiny patch model improved accuracy**, but still not latency-competitive with seed.
- **Simple conv stacks with BN/ReLU (RepVGG-ish)** gave the best practical high-accuracy result among tested options.
- **Extreme slimming/downsampling** can over-optimize latency and collapse representation quality.

## Avoid Next (what to avoid in the coming future)
- Avoid relying heavily on **depthwise-separable + many small ops** for CPU if latency is critical (operator overhead likely dominates).
- Avoid **overly tiny channel budgets** early in network (seen in `train_000001` accuracy drop).
- Avoid assuming FLOPs≈latency; prefer **CPU-kernel-friendly dense conv layouts**.
- Avoid adding architectural complexity (attention/too many residual micro-blocks) without profiling-aware simplification.

## Hypotheses (Your Hypotheses)
- A **moderately shallow dense-conv model** with careful stride placement (fewer blocks than `train_000005`) can recover much of its accuracy while cutting latency toward seed.
- Replacing some BN with **simpler inference-friendly structure** (or reducing BN count via block consolidation) may improve CPU time with limited accuracy loss.
- A **hybrid candidate** between `train_000004` and `train_000005` (conv stem + very small global-mixing head) might yield better tradeoff than pure transformer or pure deep conv.
- **Label smoothing near 0.05–0.1** seems safe; major gains are more architectural than loss-function tweaks.
- Next generation should target **two fronts**:
  - one “fast-but-not-too-tiny” model aiming to beat seed accuracy while staying near seed latency,
  - one “accuracy frontier” model improving beyond 0.21 without exploding latency further.
[2026-03-16T01:57:49+00:00] Generation:1
## Summary (generation summary)
- **Best overall tradeoff this generation:** `train_000007` with **0.2056 accuracy** at **0.0648 ms**.
- `train_000007` is a strong Pareto-style point vs prior best-accuracy parent (`train_000005`: 0.2103, 0.1345):  
  - only **-0.0047 accuracy** drop, but about **2.1× faster** CPU inference.
- `train_000008` also performed well: **0.1918 accuracy**, **0.0620 ms** (slightly faster than `000007`, lower accuracy).
- `train_000010` did **not** improve frontier: **0.2061 accuracy** but **0.1388 ms** (slower than `000005` and less accurate).
- `train_000006` and `train_000009` were clear regressions (low accuracy and high latency).
- No candidate dominated seed on both metrics, but `000007` got close to seed latency while massively improving accuracy.

## Lessons (lessons leant)
- **Shallow strided Conv-BN pyramids are currently the best balance** in this environment.
- **BatchNorm appears important for optimization quality**; no-BN variants underperformed significantly.
- **“Wider + deeper” Rep-style scaling** did not pay off here; latency rose sharply with only marginal/negative accuracy change.
- A **tiny hybrid attention block** can be viable (`000008`), but still trails the best conv-only balance model.
- Operator count/depth still matters strongly for CPU latency; compact stage design is key.

## Avoid Next (what to avoid in the coming future)
- Avoid **no-BN plain stacks** as primary direction (e.g., `000006`) unless very carefully tuned.
- Avoid **residual no-BN dense-conv blocks** (`000009`): they were both slow and weak in accuracy.
- Avoid blindly pushing **late-stage width/depth** (`000010`)—cost increased without frontier gain.
- Avoid architectures that add conv layers without clear spatial reduction benefits.

## Hypotheses (Your Hypotheses)
- A refined `000007`-like model (same depth class) with **small channel reallocation** (e.g., slightly stronger mid-stage, lighter late stage) could improve accuracy at near-identical latency.
- A **single lightweight global-mixing step at 4×4 tokens** (instead of 8×8) may recover some of `000008`’s global context benefit with less overhead.
- **Loss-only tweaks** (label smoothing around 0.04–0.08) are unlikely to move frontier much alone; architecture dominates.
- Next generation should focus on:
  - one **latency-near-seed** candidate (~0.056–0.062 ms) targeting >0.19 accuracy,
  - one **balanced frontier** candidate (~0.065–0.08 ms) targeting ≥0.21 accuracy.
[2026-03-16T01:59:18+00:00] Generation:2
## Summary (generation summary)
- **Excellent generation overall**: 4/5 candidates are at or above prior strong-accuracy levels, and 1 candidate set a new speed-accuracy balance point.
- **Best accuracy:** `train_000013` with **0.2298 acc**, **0.0864 ms** (new top accuracy so far, but slower).
- **Best balanced gain:** `train_000012` with **0.2226 acc**, **0.0685 ms**.
  - Improves over prior best-balanced parent `train_000007` (**0.2056 @ 0.0648 ms**) by **+0.0170 acc** for small latency increase.
  - Improves over prior best-accuracy parent `train_000005` (**0.2103 @ 0.1345 ms**) on **both** metrics (higher acc + much faster).
- **Also strong:** `train_000011` at **0.2212 acc**, **0.0710 ms** (close to `000012`).
- **Fast frontier point:** `train_000015` at **0.2078 acc**, **0.0522 ms**:
  - **Faster than seed-like latency regime** and still high accuracy.
  - Dominates `train_000007` on both metrics (higher acc, lower ms).
- `train_000014` underperformed relative to siblings: **0.2086 acc**, **0.0654 ms** (pointwise head did not help).

## Lessons (lessons leant)
- **Low-resolution refinement works very well**:
  - Single residual refinement at 4×4 (`000012`) gave major gains at modest cost.
- **Attention at reduced token count is effective for accuracy**:
  - 4×4-token hybrid (`000013`) gave the top accuracy, confirming global mixing benefit when done cheaply.
- **Pure dense conv remains latency-efficient**:
  - Compact strided CNN (`000015`) achieved very strong speed while maintaining >0.20 accuracy.
- **Extra 1×1 channel-mixing head was not beneficial here**:
  - `000014` suggests added pointwise stack can add overhead/optimization complexity without enough return.
- **Label smoothing in the 0.05–0.08 band remains stable**; architecture choices drove most gains.

## Avoid Next (what to avoid in the coming future)
- Avoid spending budget on **multi-layer pointwise heads** unless clearly justified (`000014` pattern).
- Avoid adding complexity at **higher spatial resolutions**; the successful additions were mostly at 4×4.
- Avoid assuming any added channel-mixing block improves frontier—validate against plain strided baselines.
- Avoid overly latency-heavy hybrid expansion (more than one transformer block) unless explicitly targeting pure accuracy frontier.

## Hypotheses (Your Hypotheses)
- A **`000012`-style backbone + slightly tuned widths** (e.g., small bump in 8×8 stage, keep 4×4 modest) may push accuracy toward **0.225+** while staying near **0.067–0.072 ms**.
- A **hybrid-lite variant of `000013`** (smaller dim or fewer heads, still 16 tokens) could retain most of its accuracy with latency pulled closer to **~0.075 ms**.
- A **new speed anchor** should branch from `000015`: slightly strengthen mid-stage channels to target **~0.210–0.215 acc** at **≤0.058 ms**.
- Best next-generation strategy:  
  - **2 candidates** around `000012` (balanced Pareto push),  
  - **2 candidates** around `000015` (fast frontier push),  
  - **1 candidate** around `000013` (accuracy frontier with controlled latency).
[2026-03-16T02:01:01+00:00] Generation:3
## Summary (generation summary)
- **Strong generation overall (5/5 successful), with new SOTA accuracy.**
- **Best accuracy:** `train_000020` at **0.2484 acc**, **0.0910 ms**  
  - Clear jump over previous best `train_000013` (**0.2298 @ 0.0864 ms**): **+0.0186 acc** for small latency increase.
- **Best balanced candidate:** `train_000019` at **0.2238 acc**, **0.0716 ms**  
  - Better than `train_000012` (**0.2226 @ 0.0685 ms**) in accuracy with modest latency cost.
- `train_000018` matched prior accuracy level (**0.2226**) but with worse latency (**0.0779 ms**) → dominated by `train_000019`.
- `train_000016` delivered a **mid-fast point** (**0.2057 @ 0.0627 ms**) but is dominated by parent `train_000015` (**0.2078 @ 0.0522 ms**).
- `train_000017` created a **new speed extreme** (**0.0415 ms**) but with reduced accuracy (**0.1888**), useful as latency anchor but not frontier on accuracy.

## Lessons (lessons leant)
- **Attention-free token mixing (MLP-Mixer style at 4×4 tokens) is highly promising** in this setup; it produced the best accuracy so far.
- **Low-resolution CSP-style partial refinement works**: improved accuracy/latency tradeoff vs full-width heavier refine variants.
- **SE/gating at low resolution did not pay off enough** here; added overhead with little/no gain relative to simpler refine blocks.
- **Aggressive slimming/projection can push latency very low**, but accuracy drops rapidly below ~0.20.
- The frontier is now clearly split:
  - **Accuracy frontier:** hybrid token-mixing (`000020`)
  - **Balanced frontier:** compact conv + cheap low-res refine (`000019`)
  - **Latency frontier:** very slim conv (`000017`)

## Avoid Next (what to avoid in the coming future)
- Avoid **adding channel attention/gates** unless tightly justified by measured gains (current SE attempt underperformed).
- Avoid **extra low-res dense conv layers** that don’t improve accuracy enough (`000018` pattern).
- Avoid replacing fast parent backbones with refinements that **fail to beat `000015` on both metrics** (`000016` case).
- Avoid over-optimizing for speed with too-small capacity unless specifically targeting an ultra-low-latency operating point.

## Hypotheses (Your Hypotheses)
- A **slightly optimized `000020` variant** (smaller dim, or leaner mixer MLP ratio) could keep most of the 0.248+ accuracy while pulling latency closer to **~0.082–0.088 ms**.
- A **2-block very-thin mixer** at same or slightly reduced dim may improve accuracy further if latency remains under ~0.10 ms.
- A **`000019` channel reallocation sweep** (e.g., modestly wider 8×8, similar 4×4) may reach **0.226–0.232 acc** near **0.070–0.076 ms**.
- A **conv-stem + single lightweight global token mixing block** (post-CSP refine) might dominate current balanced points if mixer cost is carefully constrained.
- Next generation should allocate:
  - **2 candidates** to `000020`-family latency-trimmed accuracy push,
  - **2 candidates** to `000019`-family balanced Pareto push,
  - **1 candidate** as extreme low-latency anchor (sub-0.045 ms) with best possible retained accuracy.
[2026-03-16T02:03:03+00:00] Generation:4
## Summary (generation summary)
- **Excellent generation; major frontier improvement.**
- New best **accuracy overall**: `train_000025` at **0.2732 acc**, **0.0987 ms** (clear jump from prior best 0.2484).
- New strong **balanced point**: `train_000022` at **0.2522 acc**, **0.0730 ms**.
  - This is especially important: it **beats prior parent `train_000019` on both metrics** (0.2238 @ 0.0716) in accuracy with only tiny latency increase, and strongly improves the tradeoff region.
- `train_000021` is also very strong: **0.2630 @ 0.0881 ms** (good mid between 000022 and 000025).
- `train_000023` is a minor conv-only improvement over `train_000019`: **0.2246 @ 0.0725 ms** (small accuracy gain, small latency penalty).
- `train_000024` underwhelming: **0.2119 @ 0.0679 ms** (faster but too much accuracy loss; dominated by better tradeoff points).

## Lessons (lessons leant)
- **Hybridization is decisively working**: conv stem + low-res token mixing consistently outperformed pure-conv variants.
- **Dual-head complementarity helped most**: combining pooled-conv logits + token-mixed logits (`000025`) gave the largest accuracy gain.
- **One lightweight mixer after CSP refine is highly efficient** (`000022`): strong accuracy at near-balanced latency.
- **Pure conv refinements are near saturation** in this regime (`000023` only marginal gain).
- **Two compact mixer blocks are viable** when width is controlled (`000021`), but latency climbs as expected.
- Label smoothing in **~0.07–0.08** remained stable for high-accuracy hybrids.

## Avoid Next (what to avoid in the coming future)
- Avoid spending many trials on **conv-only low-res refinements** as primary path; gains appear limited versus hybrid mixers.
- Avoid **over-prioritizing ultra-fast slim models** like `000024` pattern unless explicitly targeting latency floor; accuracy drop is steep.
- Avoid blindly increasing mixer complexity without a compensating mechanism (e.g., dual-head or efficient projection).
- Avoid architectures that add latency but do not create a new Pareto point relative to `000022`/`000021`.

## Hypotheses (Your Hypotheses)
- A **leaner dual-head hybrid** (slightly reduced dim from `000025`, or thinner channel MLP) could keep much of 0.273-level accuracy while pulling latency closer to **~0.090–0.095 ms**.
- A **single-mixer + dual-head** variant may match/exceed `000021` accuracy with latency nearer `000022` (**~0.074–0.082 ms**).
- **CSP+projection tuning** in `000022` family (small width bump or better token hidden size) could target **0.255–0.262 acc** under **~0.078 ms**.
- A **knowledge-combining head without full dual linear cost** (shared classifier input from gated fusion of pooled and token features) may recover `000025` gains at lower latency.
- Next generation split suggestion:
  - **2 candidates**: `000025`-family latency-trimmed accuracy push,
  - **2 candidates**: `000022`-family balanced Pareto push,
  - **1 candidate**: fast anchor constrained to stay near **≤0.070 ms** but aiming to recover >0.22 acc.
[2026-03-16T02:05:05+00:00] Generation:5
## Summary (generation summary)
- Generation 5 was **mixed-to-negative** versus the current frontier from Generation 4.
- Best candidate this round by raw accuracy:
  - `train_000029`: **0.2562 acc**, **0.1045 ms**  
  - But it is **dominated by prior `train_000025`** (**0.2732 acc**, **0.0987 ms**).
- Most candidates were dominated by existing points:
  - `train_000026` (**0.2152, 0.0730 ms**) dominated by older balanced conv/hybrid variants.
  - `train_000027` (**0.2363, 0.0775 ms**) and `train_000030` (**0.2390, 0.0784 ms**) both dominated by `train_000022` (**0.2522, 0.0730 ms**).
- One useful operating-point addition:
  - `train_000028`: **0.2228 acc**, **0.0654 ms**  
  - Not frontier-dominant globally, but a **reasonable fast-mid tradeoff** (faster than most >0.22 models).

## Lessons (lessons leant)
- **Single-classifier gated fusion (`000026`) underperformed**; likely adds optimization complexity without enough representational gain.
- **Two-block mixer + richer token stats (`000027`) helped vs weak models**, but still not enough to beat the strong `000022` baseline.
- **Lean backbone + tiny mixer (`000028`) is the most promising speed-conscious direction** from this batch.
- **Dual-logit blending (`000029`) can raise accuracy**, but latency cost was too high in this instantiation.
- **Cross-scale dual-token branches (`000030`) gave modest gains but no Pareto breakthrough**; added branch overhead likely not justified.

## Avoid Next (what to avoid in the coming future)
- Avoid **extra fusion complexity** (gates/stat-fusion/multi-branch token heads) unless it clearly beats `000022` in both metrics region.
- Avoid **accuracy-push widening** that pushes latency above ~0.10 ms without surpassing `000025` accuracy.
- Avoid architectures that are **strictly interior points** to known frontier anchors (`000022`, `000021`, `000025`, `000015`).

## Hypotheses (Your Hypotheses)
- The next gains likely come from **refining `000022`-style simplicity**, not adding heads:
  - Slight channel reallocation and/or token-hidden tuning in a **single-mixer CSP hybrid**.
- A strong target is a model around:
  - **0.255+ accuracy at ≤0.078 ms** (improve on `000022` region),
  - or **0.225+ at ≤0.062 ms** (improve fast-mid regime beyond `000028`).
- For accuracy frontier attempts, try **leaner dual-path variants** only if fusion is minimal-cost (e.g., shared head + additive feature fusion), aiming to challenge `000025` without crossing ~0.10 ms.
- Keep one candidate focused on **fast anchor evolution** from `000028`/`000015` lineage (minimal extra branches, one tiny mixer max).



# Recent entries

# Experiments

Append-only history of trial inputs, suggestions, and outcomes.

Output format accepted:
Markdown explanation on what you are planning to do with each of the variations one after the other (This for documentation purposes)
Markdown sections with `### FILE: <name>.py` followed by a python code block.
```

## 2. assistant

```text
Planned variation strategy (Generation 6), aligned with recent lessons:

1. **`train_000031.py`**: A **balanced single-mixer hybrid** (conv stem + CSP-like low-res refine + one mixer block).  
   Goal: improve on strong balanced points by keeping global mixing but minimizing branch overhead.

2. **`train_000032.py`**: A **fast-mid lightweight hybrid** with smaller channels and one tiny mixer.  
   Goal: target better speed while preserving more accuracy than pure tiny conv baselines.

3. **`train_000033.py`**: An **accuracy-push hybrid** with two mixer blocks and cheap feature fusion (token + pooled conv concat).  
   Goal: push upper accuracy frontier without going to overly complex multi-branch logit blending.

4. **`train_000034.py`**: A **conv-only strong baseline refresh** (no mixer), with low-res residual refinement.  
   Goal: retain CPU-friendly dense conv path and provide a robust latency/accuracy anchor.

5. **`train_000035.py`**: A **projection-assisted fast hybrid** (narrow stem, project at 4x4, tiny mixer).  
   Goal: keep runtime low while adding one global interaction step at reduced embedding width.

---

### FILE: train_000031.py
```python
"""
Balanced conv-mixer hybrid with CSP-like low-resolution refinement.

Inspiration:
- Parent train_000021's efficient 4x4 token mixing.
- Parent train_000023's strong low-resolution residual refinement.
- Recent generation lessons favoring simple single-mixer hybrids over heavy fusion.

Changes added here:
- Introduces a CSP-style partial refinement at 4x4 to improve feature diversity cheaply.
- Uses a single compact Mixer block on 16 tokens for global context.
- Fuses token and pooled-conv features additively before one classifier head to keep latency controlled.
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
        hidden = max(16, right - 8)

        self.left = nn.Identity()
        self.right = nn.Sequential(
            nn.Conv2d(right, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, right, 1, bias=False),
            nn.BatchNorm2d(right),
        )
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [x.shape[1] // 2, x.shape[1] - x.shape[1] // 2], dim=1)
        y2 = x2 + self.right(x2)
        y = torch.cat([self.left(x1), y2], dim=1)
        return self.out(y)


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class BalancedCSPMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 120
        self.stem = nn.Sequential(
            cbr(3, 40, 1),
            cbr(40, 72, 2),
            cbr(72, 104, 2),
            cbr(104, dim, 2),
        )
        self.refine = CSPRefine(dim)
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=24, channel_hidden=216)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))  # [B, C]

        tok = x.flatten(2).transpose(1, 2)  # [B, 16, C]
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        feat = conv_feat + tok_feat
        return self.head(feat)


def build_model() -> nn.Module:
    return BalancedCSPMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)
```

### FILE: train_000032.py
```python
"""
Fast-mid compact hybrid CNN with one tiny mixer stage.

Inspiration:
- Parent train_000001's low-overhead conv pyramid for CPU speed.
- Parent train_000021's insight that one 4x4 mixing step can boost representation quality.

Changes added here:
- Keeps a narrower conv backbone for latency.
- Adds a lightweight residual refinement at 4x4.
- Uses one small Mixer block to inject global token interaction with minimal overhead.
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


class ResidualRefine(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class FastTinyMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 96
        self.stem = nn.Sequential(
            cbr(3, 32, 1),
            cbr(32, 56, 2),
            cbr(56, 80, 2),
            cbr(80, dim, 2),
        )
        self.refine = ResidualRefine(dim)
        self.mixer = MixerBlock(dim=dim, num_tokens=16, token_hidden=16, channel_hidden=160)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.fc(x)


def build_model() -> nn.Module:
    return FastTinyMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)
```

### FILE: train_000033.py
```python
"""
Accuracy-oriented conv-mixer model with lean dual-feature fusion.

Inspiration:
- Parent train_000021's two-block mixer capacity for richer token interaction.
- Parent train_000023's low-resolution bottleneck refinement.
- Recent strong hybrids showing complementary pooled-conv and token features.

Changes added here:
- Increases 4x4 embedding width moderately for representation power.
- Uses two compact mixer blocks for stronger global mixing.
- Concatenates pooled-conv and token-mean features into one classifier head (no dual-logit branch).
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


class BottleneckRefine(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class AccuracyFusionMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dim = 128
        self.stem = nn.Sequential(
            cbr(3, 44, 1),
            cbr(44, 76, 2),
            cbr(76, 108, 2),
            cbr(108, dim, 2),
        )
        self.refine = BottleneckRefine(channels=dim, hidden=104)
        self.mixer = nn.Sequential(
            MixerBlock(dim=dim, num_tokens=16, token_hidden=32, channel_hidden=256),
            MixerBlock(dim=dim, num_tokens=16, token_hidden=32, channel_hidden=256),
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim * 2, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)

        conv_feat = x.mean(dim=(2, 3))
        tok = x.flatten(2).transpose(1, 2)
        tok = self.mixer(tok)
        tok_feat = self.norm(tok).mean(dim=1)

        fused = torch.cat([conv_feat, tok_feat], dim=1)
        return self.head(fused)


def build_model() -> nn.Module:
    return AccuracyFusionMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.08)
```

### FILE: train_000034.py
```python
"""
Conv-only refined baseline focused on CPU-friendly dense operations.

Inspiration:
- Parent train_000023's pure-conv success with low-res residual refinement.
- Earlier lessons showing dense 3x3 conv stacks are often better CPU kernels than many micro-ops.

Changes added here:
- Slightly rebalanced channel progression for stronger 8x8/4x4 features.
- Uses two lightweight residual refine blocks at 4x4 for extra nonlinearity.
- Keeps plain GAP + linear head for stable optimization and low overhead.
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


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class ConvRefineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 36, 1),
            cbr(36, 64, 2),
            cbr(64, 96, 2),
            cbr(96, 128, 2),
        )
        self.refine = nn.Sequential(
            ResidualConvBlock(128),
            ResidualConvBlock(128),
        )
        self.tail = cbr(128, 152, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(152, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.refine(x)
        x = self.tail(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ConvRefineCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.06)
```

### FILE: train_000035.py
```python
"""
Fast hybrid with low-resolution projection and tiny token mixer.

Inspiration:
- Parent train_000001's compact early-downsampling efficiency.
- Parent train_000021's low-token-count mixer at 4x4.
- Recent fast-mid candidates suggesting one tiny global-mixing step is often worthwhile.

Changes added here:
- Keeps a narrow conv stem for speed, then projects 4x4 features to a smaller mixer width.
- Applies one very small Mixer block at projected width to limit MLP cost.
- Uses direct token-mean head for minimal classifier overhead.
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


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_tokens: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, num_tokens),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class ProjectedFastMixerCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            cbr(3, 28, 1),
            cbr(28, 48, 2),
            cbr(48, 72, 2),
            cbr(72, 88, 2),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(88, 72, 1, bias=False),
            nn.BatchNorm2d(72),
            nn.ReLU(inplace=True),
        )
        self.mixer = MixerBlock(dim=72, num_tokens=16, token_hidden=16, channel_hidden=128)
        self.norm = nn.LayerNorm(72)
        self.fc = nn.Linear(72, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.mixer(x)
        x = self.norm(x).mean(dim=1)
        return self.fc(x)


def build_model() -> nn.Module:
    return ProjectedFastMixerCNN()


loss_fn = nn.CrossEntropyLoss(label_smoothing=0.07)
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
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.3-codex/candidates/train_000031.py</candidate_file>
  <parent_names>
    <item>train_000023</item>
    <item>train_000001</item>
    <item>train_000021</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2491</score>
  <metric_values>{'accuracy': 0.2491, 'cpu_inference_ms': 0.09978914453157017}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T02:06:21+00:00</created_at>
  <completed_at>2026-03-16T02:06:25+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t002_train_000032</trial_id>
  <generation>6</generation>
  <candidate_name>train_000032</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.3-codex/candidates/train_000032.py</candidate_file>
  <parent_names>
    <item>train_000023</item>
    <item>train_000001</item>
    <item>train_000021</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2584</score>
  <metric_values>{'accuracy': 0.2584, 'cpu_inference_ms': 0.06937369531279103}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T02:06:25+00:00</created_at>
  <completed_at>2026-03-16T02:06:28+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t003_train_000033</trial_id>
  <generation>6</generation>
  <candidate_name>train_000033</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.3-codex/candidates/train_000033.py</candidate_file>
  <parent_names>
    <item>train_000023</item>
    <item>train_000001</item>
    <item>train_000021</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2831</score>
  <metric_values>{'accuracy': 0.2831, 'cpu_inference_ms': 0.11196448828165728}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T02:06:28+00:00</created_at>
  <completed_at>2026-03-16T02:06:31+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t004_train_000034</trial_id>
  <generation>6</generation>
  <candidate_name>train_000034</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.3-codex/candidates/train_000034.py</candidate_file>
  <parent_names>
    <item>train_000023</item>
    <item>train_000001</item>
    <item>train_000021</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2033</score>
  <metric_values>{'accuracy': 0.2033, 'cpu_inference_ms': 0.09525201171900477}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T02:06:31+00:00</created_at>
  <completed_at>2026-03-16T02:06:35+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g006_t005_train_000035</trial_id>
  <generation>6</generation>
  <candidate_name>train_000035</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openai_gpt-5.3-codex/candidates/train_000035.py</candidate_file>
  <parent_names>
    <item>train_000023</item>
    <item>train_000001</item>
    <item>train_000021</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.218</score>
  <metric_values>{'accuracy': 0.218, 'cpu_inference_ms': 0.06212335937583191}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T02:06:35+00:00</created_at>
  <completed_at>2026-03-16T02:06:38+00:00</completed_at>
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
## Summary (generation summary)
- **Very strong generation overall (4/5 useful, 2 major frontier shifts).**
- **New best accuracy overall:** `train_000033` at **0.2831 acc**, **0.1120 ms**.  
  - Beats prior best-accuracy `train_000025` (**0.2732 @ 0.0987 ms**) by **+0.0099 acc**, with latency increase.
- **New best balanced Pareto point:** `train_000032` at **0.2584 acc**, **0.0694 ms**.  
  - **Dominates prior `train_000022`** (**0.2522 @ 0.0730 ms**) on both metrics.
- `train_000031` (**0.2491 @ 0.0998 ms**) is decent but mostly interior (too slow for its accuracy).
- `train_000035` (**0.2180 @ 0.0621 ms**) is a usable fast-mid point, but not a major frontier breakthrough.
- `train_000034` (**0.2033 @ 0.0953 ms**) clearly regressed.

## Lessons (lessons leant)
- **Single lightweight mixer + compact conv stem is currently the strongest tradeoff recipe** (`000032`).
- **Accuracy can still be pushed higher with stronger hybridization** (two-block mixer + feature fusion in `000033`), but latency rises sharply.
- **Conv-only deeper low-res refinement is underperforming** in this regime (`000034`), confirming hybrid advantage.
- **Projection-to-small-dim fast hybrids** (`000035`) preserve speed but can lose too much representational power unless tuned carefully.
- The best current frontier appears split:
  - **Balanced frontier:** `000032`
  - **Accuracy frontier:** `000033`
  - **Speed anchor (historical):** still `000015`-style ultra-fast region

## Avoid Next (what to avoid in the coming future)
- Avoid **conv-only refinement-heavy variants** as primary direction (poor return on latency budget).
- Avoid **high-latency interior models** like `000031` pattern (not competitive vs `000032`/`000033` anchors).
- Avoid adding fusion complexity unless it clearly targets the **accuracy frontier**; otherwise it becomes dominated.
- Avoid overly narrow projected heads without compensating backbone strength (risk of `000035`-level underfitting).

## Hypotheses (Your Hypotheses)
- A **trimmed `000033`** (slightly smaller dim or lighter channel-MLP) could retain ~0.28-class accuracy while pulling latency closer to **~0.095–0.105 ms**.
- A **slightly widened `000032`** or tuned token-hidden/channel-hidden could target **0.262–0.268 acc** while staying under **~0.075 ms**.
- A **single-mixer + cheap feature fusion** (additive or gated-lite, not concat-heavy) may beat `000032` without large latency jump.
- Keep one candidate focused on **fast-mid Pareto** (~0.060–0.066 ms) aiming for **>0.225 acc**, using minimal mixer and stronger pre-mixer conv features.
```
