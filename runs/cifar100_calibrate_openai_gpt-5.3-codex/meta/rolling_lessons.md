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
[2026-03-16T02:06:59+00:00] Generation:6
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
[2026-03-16T02:09:00+00:00] Generation:7
## Summary (generation summary)
- **Generation 7 regressed overall** versus existing frontier anchors.
- No candidate beat key parents:
  - `train_000032` (**0.2584 acc, 0.0694 ms**) remains the strongest balanced point.
  - `train_000033` (**0.2831 acc, 0.1120 ms**) remains best accuracy.
- Best raw result in this batch:
  - `train_000036`: **0.2535 acc, 0.0912 ms** (decent accuracy, but clearly slower and less accurate than `000032`).
- Fastest in this batch:
  - `train_000038`: **0.2155 acc, 0.0608 ms** (speedy, but accuracy too low for frontier impact).
- `train_000037` and `train_000039` were clear interior points (both slower and less accurate than stronger existing models).
- `train_000040` landed near parent latency (**0.0700 ms**) but accuracy (**0.2269**) was far below `000032`.

## Lessons (lessons leant)
- **Single-mixer baseline from `000032` is hard to beat**; added fusion/gating complexity did not translate into gains.
- **Gated/additive fusion (`000036`) improved feature richness somewhat**, but incurred too much latency for its accuracy.
- **Two-mixer + projection (`000037`) appears overbuilt** for this regime; optimization and latency both worsened.
- **Token-axis Conv1d mixer (`000040`) is latency-friendly-ish**, but underpowered versus MLP-mixer-style token mixing at current widths.
- **Very light token-weighted pooling (`000038`) preserves speed**, but loses too much global interaction capacity for CIFAR-100 accuracy.

## Avoid Next (what to avoid in the coming future)
- Avoid **extra fusion heads/gates/projections** unless they show clear pointwise gains over `000032`.
- Avoid **heavier dual-mixer stacks** in this search band; they are producing dominated points.
- Avoid **novel token-mixing substitutions** (e.g., grouped Conv1d token mixer) without preserving channel/token capacity.
- Avoid spending budget on models that end up in the **0.09–0.11 ms band without approaching `000033` accuracy**.

## Hypotheses (Your Hypotheses)
- Best next step is to **iterate tightly around `000032`**:
  - tiny width reallocations (slightly stronger 8×8 stage, similar 4×4),
  - one mixer only, minimal head complexity.
- A promising target is:
  - **0.262–0.268 acc at ≤0.075 ms** (balanced frontier push beyond `000032`).
- For accuracy frontier:
  - try a **trimmed `000033`** with reduced mixer hidden sizes / lighter fusion aiming for
  - **~0.278–0.284 acc at ~0.100–0.108 ms**.
- Keep one fast-mid candidate focused on:
  - **~0.062–0.067 ms with >0.225 acc**, using simple conv + one very cheap global mixing step only.
