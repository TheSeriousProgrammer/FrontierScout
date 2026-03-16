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
[2026-03-16T03:02:54+00:00] Generation:6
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
[2026-03-16T03:03:58+00:00] Generation:7
- **Summary (generation summary)**
  - New best this gen: **train_000039** at 0.2628 acc / 0.0609 ms — very close to all-time accuracy leader (0.2646) with far lower latency than the old 0.393 ms model.
  - **train_000037**: 0.2582 acc / 0.0542 ms — fastest among high-accuracy contenders; strong Pareto point.
  - Other variants underperformed: 000036 (0.2453 / 0.0601), 000038 (0.2426 / 0.0588), 000040 (0.2451 / 0.0775).

- **Lessons (lessons leant)**
  - Fused enrichment after a stride-2 stem plus a modestly widened tail (000037) yields excellent speed with competitive accuracy.
  - A single fused block + moderate width (head 120) with one 5x5 mid-stage (000039) improves accuracy substantially while keeping latency ~0.06 ms.
  - Over-widening tails (e.g., 140 head in 000040) or dual-head stacks without careful width (000036/000038) didn’t improve accuracy and sometimes increased latency.

- **Avoid Next (what to avoid in the coming future)**
  - Pushing head width to 140+ without compensating gains — latency rises, accuracy stalls.
  - Adding extra stride-1 head blocks without targeted width/expansion tuning; the dual-head 5x5/3x3 variants didn’t beat simpler designs.
  - Narrow early stems with heavy tails; the balance matters for both accuracy and speed.

- **Hypotheses (Your Hypotheses)**
  - Refine 000039: try a slightly wider head (e.g., 128–132) or swap the final 3x3 to 5x5 while keeping latency ≤0.065 ms; small SE reduction tweaks early could save compute.
  - Refine 000037: experiment with a tiny mid-width bump (e.g., 24→28 or 64→72) or an extra lightweight head block at 128 with controlled expansion to push accuracy toward ≥0.264 without breaking the ~0.055 ms latency.
  - Explore a hybrid of 000037/000039: fused stride-1 after a stride-2 stem, mid 5x5, head 124–128 with one or two stride-1 blocks, aiming for ≥0.263 acc and <0.065 ms.
