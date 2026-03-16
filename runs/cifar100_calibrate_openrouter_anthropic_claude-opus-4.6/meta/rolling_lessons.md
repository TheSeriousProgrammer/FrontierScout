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
[2026-03-16T04:06:45+00:00] Generation:6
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
[2026-03-16T04:09:30+00:00] Generation:7
# Generation 7 Bulletin

## Summary

**Generation 7 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 0.121 | 0.051 | Baseline |
| train_000032 | 0.319 | 0.054 | Gen 6 fast Pareto (reference) |
| train_000035 | 0.332 | 0.089 | Gen 6 mid Pareto (parent) |
| train_000021 | 0.349 | 0.137 | Gen 4 accuracy champion (parent) |
| train_000036 | 0.299 | 0.066 | 28-base + 2 residuals — below expectations |
| train_000037 | 0.293 | 0.110 | 32-base + 3 residuals — **worse than 2 residuals** |
| train_000038 | 0.319 | 0.133 | 36-base + 2 residuals — dominated by train_000035 |
| train_000039 | 0.323 | 0.124 | 40-base rerun — again below train_000021's 0.349 |
| train_000040 | 0.302 | 0.056 | 24-base + 3 residuals — marginal vs train_000032 |

**No new Pareto points this generation.** All candidates are dominated by existing Pareto front members.

**Current Pareto front unchanged:** train_000024 (0.277, 0.049ms) → train_000032 (0.319, 0.054ms) → train_000035 (0.332, 0.089ms) → train_000018 (0.335, 0.120ms) → train_000021 (0.349, 0.137ms)

## Lessons

- **The final BN+GELU after residuals may NOT be universally helpful** — train_000032 (0.319, 0.054ms) used this trick and worked great. But train_000036 (28-base, 0.299, 0.066ms) with the same pattern was much worse than expected. The 28-base width may be an awkward size — not as efficient as 24 or 32 (both multiples of 8).

- **Three pre-act residuals confirmed harmful at ALL widths** — train_000037 (32-base, 3 residuals, 0.293) was dramatically worse than train_000035 (32-base, 2 residuals, 0.332), losing -3.9% accuracy. train_000040 (24-base, 3 residuals, 0.302) barely matched train_000032 (24-base, 2 residuals, 0.319) while being slower. **The third residual block definitively hurts, regardless of width.** Two residuals is the hard ceiling.

- **36-base is not a productive width** — train_000038 (36-base, 0.319, 0.133ms) was dominated by train_000035 (32-base, 0.332, 0.089ms) — worse on BOTH metrics. Non-power-of-2, non-multiple-of-8 widths (36) continue to underperform. This confirms the Gen 5 lesson about odd widths (train_000030 at 36-base also failed).

- **28-base is also unproductive** — train_000036 (28-base, 0.299, 0.066ms) was worse than train_000032 (24-base, 0.319, 0.054ms) despite being wider. The 28-base width (not a multiple of 8) is inefficient. **Stick to multiples of 8: 24, 32, 40.**

- **train_000021's 0.349 is confirmed as a lucky outlier** — train_000039 (exact clone, 0.323, 0.124ms) is the THIRD attempt at this architecture. Results: 0.349, 0.298, 0.323. Mean ~0.323, std ~0.026. The architecture's expected accuracy is ~0.32, not 0.35. The Pareto front's accuracy champion may be based on variance, not true superiority.

- **The Pareto front is very mature** — 7 generations of optimization with the proven recipe (4 downsampling blocks + 2 pre-act residuals + FC head with BN1d) have been thoroughly explored at widths 24, 28, 32, 36, 40, 44. Only 24, 32, and 40 work well. Further gains likely require fundamentally different approaches.

## Avoid Next

- **Avoid 3+ residual blocks** — definitively harmful at every width tested (24, 32, 44). Two is the hard ceiling.
- **Avoid non-multiple-of-8 base widths (28, 36, 44)** — consistently underperform adjacent power-of-2 or multiple-of-8 widths
- **Avoid re-running train_000021** — three runs confirm mean ~0.323, the 0.349 was an outlier
- **Avoid incremental variations on the 4-block + 2-residual recipe** — the design space is exhausted for widths 24/32/40
- **Avoid the assumption that train_000021's 0.349 is reproducible** — plan around ~0.33 expected accuracy for the 40-base architecture

## Hypotheses

1. **Fundamentally different architectures needed to break the accuracy ceiling** — The 4-block + 2-residual recipe has been fully explored. To reliably exceed ~0.33, we may need: (a) ConvMixer/patch-based approaches, (b) depthwise separable convolutions for parameter efficiency, or (c) multi-scale feature aggregation (FPN-lite).

2. **ConvMixer-style architecture** — A patch embedding (e.g., Conv2d with stride 4) followed by repeated depthwise conv + pointwise conv blocks could be more parameter-efficient. The patch embedding replaces the 4 downsampling blocks with a single strided conv, saving inference time.

3. **Residual blocks at MULTIPLE spatial resolutions** — All current architectures only use residuals at 2x2 spatial. Adding one residual at 4x4 (block 3's output) might improve gradient flow through the backbone without much cost.

4. **Two-branch architecture** — A fast narrow path (for speed) merged with a wider slow path (for accuracy) could provide a better accuracy-speed tradeoff. But this adds architectural complexity.

5. **The 32-base architecture (train_000035) is the most reliable performer** — 0.332 at 0.089ms with low variance. Future accuracy-focused efforts should build on 32-base rather than 40-base.

6. **Depthwise separable convolutions in residual blocks** — Replace the 3x3 conv in residual blocks with depthwise 3x3 + pointwise 1x1. This reduces parameters by ~9x per residual, potentially allowing more residual blocks or wider channels within the same inference budget.
