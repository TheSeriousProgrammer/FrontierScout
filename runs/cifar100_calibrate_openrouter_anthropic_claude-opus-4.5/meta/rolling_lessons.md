[2026-03-16T03:41:50+00:00] Generation:0
## Summary

**Generation 0 Results:**

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 12.23% | 0.049 | Baseline - very fast, low accuracy |
| train_000001 | **25.93%** | 0.065 | **Best tradeoff** - BatchNorm added |
| train_000002 | 21.11% | 0.208 | ResNet-style, slower than expected |
| train_000003 | 13.65% | 0.360 | Wide + dropout, underperformed |
| train_000004 | 25.18% | 0.537 | Depthwise separable, good accuracy but slow |
| train_000005 | 24.51% | 0.409 | VGG-style, decent but slow |

**Winner: train_000001** - Achieved 2.1x accuracy improvement (12.23% → 25.93%) with only 33% inference time increase (0.049ms → 0.065ms). This is a clear Pareto improvement.

## Lessons

- **BatchNorm is crucial**: Simply adding BatchNorm to a simple CNN doubled accuracy with minimal inference overhead
- **Depth ≠ speed on CPU**: ResNet and deeper architectures significantly hurt CPU inference time
- **Depthwise separable convolutions are NOT faster on CPU**: Despite being designed for efficiency, they performed poorly (0.537ms) - likely due to poor CPU optimization for grouped convolutions
- **Dropout during training hurts with limited epochs**: train_000003 with heavy dropout underperformed, suggesting the evaluator may use limited training epochs
- **Simple architectures win for CPU inference**: The straightforward Conv+BN+ReLU+Pool pattern in train_000001 was most efficient

## Avoid Next

- **Avoid depthwise separable convolutions** - they don't translate to CPU speed gains
- **Avoid excessive dropout** (especially Dropout2d) - hurts learning with limited training budget
- **Avoid deep residual networks** - too much overhead for the accuracy gain
- **Avoid wide fully-connected layers** - they add latency without proportional accuracy gains
- **Avoid complex block structures** - keep architecture simple for CPU efficiency

## Hypotheses

1. **Scaling train_000001 carefully could yield better results**: Adding one more conv block with slightly more channels while keeping BatchNorm pattern
2. **Reducing channels but adding more layers with BN might work**: The BN benefit might allow slightly deeper networks without accuracy loss
3. **Label smoothing in loss function might help**: Could improve generalization on CIFAR-100's 100 classes
4. **Squeeze-and-Excitation (SE) blocks might add accuracy cheaply**: Channel attention with minimal compute overhead
5. **Larger initial conv filters (5x5 or 7x7) on first layer only**: Might capture more context early without adding too many layers
[2026-03-16T03:42:58+00:00] Generation:1
# Generation 1 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| **train_000001** (parent) | **25.93%** | **0.065** | Still best tradeoff |
| train_000006 | 26.49% | 0.070 | Deeper CNN - marginal improvement |
| train_000007 | 23.15% | 0.076 | SE attention - hurt accuracy |
| train_000008 | 23.00% | 0.065 | Label smoothing - hurt accuracy |
| train_000009 | 20.59% | 0.149 | Wider + fewer pools - significantly worse |
| train_000010 | 24.22% | 0.074 | Rich head - slightly worse |

**Best new candidate: train_000006** achieved 26.49% accuracy (slight improvement over train_000001's 25.93%) with minimal inference increase (0.070ms vs 0.065ms). However, the improvement is marginal.

**No clear Pareto improvement this generation** - train_000006 trades ~8% more inference time for ~2% accuracy gain, which may not dominate train_000001.

## Lessons

- **Adding depth carefully works**: train_000006's extra conv layers at 4x4 resolution improved accuracy slightly without major speed penalty
- **SE blocks hurt more than helped**: Despite being lightweight, SE attention decreased accuracy - likely adds parameters that can't be trained well in limited epochs
- **Label smoothing hurt accuracy**: With limited training budget, the regularization effect seems counterproductive
- **Preserving spatial resolution is costly**: train_000009's approach of fewer pools but at 8x8 resolution dramatically increased inference time (2.3x) while hurting accuracy
- **Rich classifier heads don't help much**: The extra FC layer in train_000010 didn't improve results
- **train_000001's architecture is near-optimal for this tradeoff**: Simple Conv+BN+ReLU+Pool pattern remains hard to beat

## Avoid Next

- **Avoid SE/attention mechanisms** - they add complexity without benefit under limited training
- **Avoid label smoothing** - hurts with short training runs
- **Avoid preserving large spatial resolutions** - the compute cost isn't worth it on CPU
- **Avoid complex classifier heads** - single linear layer is sufficient
- **Avoid regularization techniques** (dropout, label smoothing) - training budget seems too limited

## Hypotheses

1. **Stick closer to train_000001 structure**: The 4-block Conv+BN+ReLU+Pool pattern is well-optimized; only minor tweaks should be tried
2. **Try slightly different channel configurations**: Maybe 32→64→128→192 or 32→64→96→160 could hit a better tradeoff
3. **Try 2 conv layers per block before pooling**: Like VGG-style but keeping it shallow (total 6-8 conv layers)
4. **LeakyReLU or ELU instead of ReLU**: Might help gradient flow without adding inference cost
5. **Reduce channels slightly to speed up while maintaining accuracy**: Try 24→48→96→192 to get faster inference
6. **Add a single extra conv in middle blocks only**: train_000006's approach worked; maybe adding conv specifically at 8x8 resolution could help
[2026-03-16T03:44:19+00:00] Generation:2
# Generation 2 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 12.23% | 0.049 | Original baseline |
| train_000001 (parent) | 25.93% | 0.065 | Still strong contender |
| train_000006 (parent) | 26.49% | 0.070 | Best accuracy so far |
| **train_000011** | **16.95%** | **0.042** | **🏆 PARETO WINNER - beats seed on BOTH metrics!** |
| train_000012 | 23.99% | 0.069 | Optimized channels - slightly worse than parent |
| train_000013 | 21.15% | 0.144 | VGG-style - too slow, hurt accuracy |
| train_000014 | 26.46% | 0.080 | LeakyReLU - similar accuracy, slower |
| train_000015 | 24.59% | 0.085 | Wider middle - worse tradeoff |

**Key Achievement: train_000011 dominates the seed!**
- Accuracy: 16.95% vs 12.23% (+38.6% relative improvement)
- Inference: 0.042ms vs 0.049ms (-14.3% faster!)

This is a clear Pareto improvement over the seed, establishing a new point on the efficiency frontier.

## Lessons

- **Smaller models with BatchNorm can beat larger models without it**: train_000011 (24→48→96 channels) outperformed seed (32→64→160) on BOTH metrics
- **VGG-style double convs are expensive on CPU**: train_000013's 2x conv per block added 2.2x inference time - not worth it
- **LeakyReLU doesn't help with BatchNorm**: train_000014 showed no accuracy gain over ReLU variant (train_000006) while being slower
- **Channel count reduction works**: Going from 32→64→128→256 to 24→48→96 cut inference significantly while BatchNorm maintained reasonable accuracy
- **Wider middle layers don't help**: train_000015's approach of expanding middle channels hurt the tradeoff
- **The 4-block structure (train_000001) remains optimal for accuracy**: 3 blocks (train_000011/012) sacrifice accuracy for speed

## Avoid Next

- **Avoid VGG-style double convolutions** - too expensive on CPU (train_000013)
- **Avoid LeakyReLU** - no benefit over ReLU when using BatchNorm
- **Avoid widening middle layers** - doesn't improve accuracy/speed tradeoff
- **Avoid reducing channels in 4-block networks** (train_000012) - just hurts accuracy without major speed gain
- **Avoid complex activation functions** - stick with ReLU

## Hypotheses

1. **Interpolate between train_000011 and train_000001**: Try 3-block with slightly more channels (28→56→112) to find middle ground on Pareto frontier
2. **Try 4-block with train_000011's channel style**: 24→48→96→128 might get closer to train_000001's accuracy while staying faster
3. **Explore 3-block variants more**: train_000011 shows 3 blocks can work; try 32→64→128 (original seed channels + BN)
4. **MaxPool vs AvgPool exploration**: Different pooling might affect speed/accuracy differently
5. **Kernel size variations**: Try 1x1 convs for channel mixing in later layers - very fast on CPU
6. **The Pareto frontier now has two anchor points**: seed→train_000011 (fast), train_000001→train_000006 (accurate); explore the gap between train_000011 (0.042ms, 16.95%) and train_000001 (0.065ms, 25.93%)
[2026-03-16T03:45:26+00:00] Generation:3
# Generation 3 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 12.23% | 0.049 | Original baseline |
| train_000011 (parent) | 16.95% | 0.042 | Previous fast Pareto point |
| train_000001 (parent) | 25.93% | 0.065 | Previous accurate anchor |
| train_000006 (parent) | 26.49% | 0.070 | Best accuracy until now |
| train_000016 | 18.08% | 0.048 | 3-block interpolated - modest |
| **train_000017** | **22.45%** | **0.044** | **🏆 NEW PARETO WINNER** |
| train_000018 | 18.67% | 0.064 | 3-block seed channels - disappointing |
| **train_000019** | **14.11%** | **0.022** | **🏆 NEW SPEED RECORD - Pareto point!** |
| **train_000020** | **25.95%** | **0.048** | **🏆 EXCELLENT - Pareto dominant!** |

**Outstanding Generation!** Three new Pareto-optimal points discovered:

1. **train_000019** (14.11%, 0.022ms): Ultra-fast, beats seed on both metrics with 2x speed!
2. **train_000017** (22.45%, 0.044ms): Bridges the gap beautifully - fast AND accurate
3. **train_000020** (25.95%, 0.048ms): **DOMINATES train_000001** - same accuracy, 26% faster!

## Lessons

- **4-block with reduced channels is optimal**: train_000017 (24→48→96→128) achieved 22.45% at 0.044ms - excellent middle ground
- **5-block reduced channels is a breakthrough**: train_000020 matches train_000001's accuracy at 74% of the inference time!
- **3-block architectures plateau around 18%**: train_000016 and train_000018 both hit ~18% regardless of channel count - depth matters more than width for accuracy
- **Ultra-small models work**: train_000019 (16→32→64) achieved 14.11% at blazing 0.022ms - clear Pareto point
- **Channel reduction doesn't hurt as much as expected**: Going from 32→64→128→192→256 to 24→48→96→160→224 maintained accuracy while cutting inference by 31%

## Avoid Next

- **Avoid 3-block architectures for accuracy goals** - they cap around 18-19% regardless of channels
- **Avoid increasing channels in 3-block models** - train_000018 (32→64→128) was slower than train_000016 (28→56→112) with similar accuracy
- **Avoid the original train_000001 channel pattern** - train_000020 proves reduced channels work better
- **Don't go below 16→32→64 channels** - diminishing returns likely

## Hypotheses

1. **train_000020 is the new baseline to beat**: Its 25.95% at 0.048ms is exceptional - try slight variations
2. **Try 5-block with even smaller channels**: 20→40→80→128→192 might push speed further while maintaining ~24% accuracy
3. **Try 6-block architecture**: If 5 blocks helps, maybe 6 blocks with small channels could push accuracy toward 28%+
4. **Interpolate between train_000017 and train_000020**: 4-block vs 5-block depth comparison at similar channel counts
5. **Explore train_000019 variants**: Can we get 15%+ at <0.025ms with 20→40→80 channels?
6. **The Pareto frontier now has 4 clear points**: train_000019 (0.022ms, 14.11%), train_000017 (0.044ms, 22.45%), train_000020 (0.048ms, 25.95%), train_000006 (0.070ms, 26.49%)
[2026-03-16T03:46:36+00:00] Generation:4
# Generation 4 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| seed | 12.23% | 0.049 | Original baseline |
| train_000019 (parent) | 14.11% | 0.022 | Previous speed champion |
| train_000017 (parent) | 22.45% | 0.044 | Previous mid-range Pareto |
| train_000006 (parent) | 26.49% | 0.070 | Previous accuracy champion |
| **train_000021** | **26.96%** | **0.050** | **🏆 NEW PARETO WINNER - Best accuracy at great speed!** |
| train_000022 | 9.22% | 0.007 | Ultra-fast but below seed accuracy |
| train_000023 | 12.45% | 0.032 | Disappointing - barely beats seed |
| train_000024 | 24.38% | 0.042 | Good but dominated by train_000021 |
| train_000025 | 18.99% | 0.101 | 1x1 convs too slow - avoid |

**Key Achievement: train_000021 dominates train_000006!**
- Accuracy: 26.96% vs 26.49% (+1.8% relative improvement)
- Inference: 0.050ms vs 0.070ms (-29% faster!)

This is a clear Pareto improvement, establishing 6-block with reduced channels as the new accuracy champion.

## Lessons

- **6-block architecture with small channels is optimal**: train_000021 (24→48→96→128→160→192) beat train_000006 on BOTH metrics - more depth with smaller channels wins
- **2-block is too shallow**: train_000022 couldn't beat seed accuracy (9.22% vs 12.23%) despite being blazing fast (0.007ms) - there's a minimum depth threshold
- **3-block with 20→40→80 disappoints**: train_000023 only got 12.45% - the 3-block architecture really caps around 14-17% regardless of tuning
- **Back-heavy channel scaling doesn't help**: train_000024 (24.38%, 0.042ms) is decent but not better than train_000017 (22.45%, 0.044ms) by much
- **1x1 convolutions are NOT fast on CPU**: train_000025 at 0.101ms was 2.3x slower than train_000017 - contrary to theory, 1x1 convs hurt CPU inference
- **Depth matters more than width for CIFAR-100**: 6 blocks with 24-channel start outperforms 4 blocks with 32-channel start

## Avoid Next

- **Avoid 2-block architectures** - too shallow to learn useful features (train_000022)
- **Avoid 1x1 convolutions** - they're slow on CPU, not fast (train_000025)
- **Avoid 3-block for accuracy goals** - caps around 14-17% (train_000023)
- **Avoid back-heavy channel scaling** - doesn't provide benefits (train_000024)
- **Avoid aggressive 4x4 pooling** - may have hurt train_000022's accuracy

## Hypotheses

1. **train_000021 is the new accuracy baseline**: 6-block with 24→48→96→128→160→192 achieves 26.96% at 0.050ms - try variations
2. **Try 7-block architecture**: If 6 blocks helped, maybe 7 blocks with even smaller channels (20→40→64→96→128→160→192) could push accuracy further
3. **Optimize train_000021's channel distribution**: Maybe 20→40→80→120→160→200 could be faster while maintaining accuracy
4. **The speed frontier is established**: train_000019 (0.022ms, 14.11%) and train_000022 (0.007ms, 9.22%) define the fast end - focus on accuracy side
5. **Try 5-block with train_000021's front channels**: 24→48→96→160→224 might hit a sweet spot between train_000021 and train_000024
6. **Current Pareto frontier**: train_000019 (0.022ms, 14.11%), train_000017 (0.044ms, 22.45%), train_000021 (0.050ms, 26.96%)
[2026-03-16T03:48:01+00:00] Generation:5
# Generation 5 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| train_000021 (parent) | 26.96% | 0.050 | Previous accuracy champion |
| train_000024 (parent) | 24.38% | 0.042 | Back-heavy 5-block |
| train_000019 (parent) | 14.11% | 0.022 | Ultra-fast baseline |
| train_000026 | 22.48% | 0.040 | 7-block - too deep, hurt accuracy |
| **train_000027** | **26.82%** | **0.044** | **🏆 PARETO WINNER - smooth scaling 6-block** |
| train_000028 | 27.29% | 0.049 | Residual - slight improvement, similar speed |
| train_000029 | 20.81% | 0.068 | 4-block enhanced - disappointing |
| **train_000030** | **30.25%** | **0.055** | **🏆 NEW ACCURACY RECORD!** |

**Outstanding Results!**

1. **train_000030** (30.25%, 0.055ms): **NEW ACCURACY CHAMPION** - First model to break 30%! The 5-block balanced architecture with uniform scaling (24→48→96→144→192) significantly outperforms train_000021.

2. **train_000027** (26.82%, 0.044ms): **PARETO WINNER** - Achieves near train_000021 accuracy (26.82% vs 26.96%) but 12% faster (0.044ms vs 0.050ms). Clear Pareto improvement.

## Lessons

- **5-block with uniform scaling is optimal**: train_000030's 24→48→96→144→192 achieved 30.25% - the 5-block depth with balanced channel growth is the sweet spot
- **7-block is too deep**: train_000026 (22.48%) performed worse than 6-block parent (26.96%) - diminishing returns from excessive depth
- **Smoother channel scaling helps**: train_000027's 24→40→64→96→144→192 achieved similar accuracy to train_000021 while being faster
- **4-block with larger channels doesn't work**: train_000029 (20.81%, 0.068ms) was both slower AND less accurate - the 4-block architecture caps out regardless of channel count
- **Lightweight residuals provide marginal gains**: train_000028 (27.29%) slightly improved accuracy over train_000021 but not significantly
- **Pool at every block works for 5-block**: train_000030 pools 5 times (32→16→8→4→2→1) unlike train_000021's selective pooling

## Avoid Next

- **Avoid 7+ block architectures** - too deep, hurts accuracy (train_000026)
- **Avoid 4-block for accuracy goals** - caps around 20-22% regardless of channels (train_000029)
- **Avoid back-heavy channel scaling** - uniform scaling outperforms it consistently
- **Avoid complex residual patterns** - marginal gains not worth the complexity
- **Avoid starting channels above 24** for 4-block models - doesn't help

## Hypotheses

1. **train_000030 is the new baseline to optimize**: 5-block with 24→48→96→144→192 achieves 30.25% - try variations
2. **Try 5-block with slightly larger channels**: 28→56→112→168→224 might push accuracy higher while staying under 0.060ms
3. **Try 5-block with smaller channels for speed**: 20→40→80→120→160 might achieve ~27% at <0.045ms
4. **Combine train_000027 and train_000030 insights**: 6-block with train_000030's pooling schedule might work
5. **The optimal depth is 5-6 blocks**: Not 4 (too shallow), not 7 (too deep)
6. **Current Pareto frontier update**: train_000019 (0.022ms, 14.11%), train_000027 (0.044ms, 26.82%), train_000021 (0.050ms, 26.96%), train_000030 (0.055ms, 30.25%)
[2026-03-16T03:49:27+00:00] Generation:6
# Generation 6 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| train_000030 (parent) | **30.25%** | 0.055 | Still accuracy champion |
| train_000028 (parent) | 27.29% | 0.049 | 6-block with residuals |
| train_000019 (parent) | 14.11% | 0.022 | Ultra-fast baseline |
| train_000031 | 29.41% | 0.059 | Enhanced channels - worse than parent |
| train_000032 | 29.20% | 0.050 | 5-block residuals - slightly worse |
| **train_000033** | **27.04%** | **0.038** | **🏆 PARETO WINNER - fast 5-block** |
| train_000034 | 28.70% | 0.052 | Uniform 6-block - decent but not better |
| train_000035 | 28.49% | 0.046 | Dropout hurt accuracy |

**Key Achievement: train_000033 establishes new Pareto point!**
- Accuracy: 27.04% at just 0.038ms - fills the gap between train_000027 (26.82%, 0.044ms) and train_000019 (14.11%, 0.022ms)
- The speed-optimized 5-block (20→40→80→120→160) achieved excellent tradeoff

**Disappointing: None beat train_000030's 30.25% accuracy**
- Larger channels (train_000031) didn't help - 29.41% vs 30.25%
- Residuals on 5-block (train_000032) didn't help - 29.20% vs 30.25%
- Dropout (train_000035) hurt - 28.49% vs 30.25%

## Lessons

- **train_000030's exact configuration is hard to beat**: The 24→48→96→144→192 pattern at 5-blocks appears to be a sweet spot that's sensitive to changes
- **Larger channels don't always help**: train_000031 (28→56→112→168→224) performed WORSE than train_000030 - diminishing returns or overfitting with limited training
- **Residuals don't help 5-block as much as 6-block**: train_000032 (29.20%) didn't improve over train_000030 (30.25%), while train_000028 showed improvement on 6-block
- **Dropout hurts even at classifier level**: train_000035 (28.49%) confirms previous findings that regularization hurts with limited training budget
- **Channel reduction works for speed**: train_000033 achieved 27.04% at 0.038ms - excellent speed/accuracy tradeoff
- **6-block with small uniform channels is decent but not optimal**: train_000034 (28.70%, 0.052ms) is reasonable but doesn't beat either train_000030 or train_000033

## Avoid Next

- **Avoid increasing channels beyond train_000030's pattern** - 28→56→112... performed worse (train_000031)
- **Avoid adding residuals to 5-block models** - doesn't provide benefit (train_000032)
- **Avoid any dropout/regularization** - consistently hurts accuracy (train_000035)
- **Avoid 6-block for accuracy goals** - 5-block with proper channels is better (train_000034 vs train_000030)
- **Avoid changing train_000030's architecture significantly** - it appears to be a local optimum

## Hypotheses

1. **train_000030 may be near-optimal for this training budget**: The exact 24→48→96→144→192 pattern seems special - try minimal variations only
2. **Try train_000030 with slightly different middle channels**: Maybe 24→48→92→140→192 or 24→48→100→148→192 could marginally improve
3. **Explore between train_000033 and train_000030**: Try 22→44→88→132→176 to find intermediate Pareto point (~28.5% at ~0.045ms)
4. **Focus on speed frontier**: train_000033 (0.038ms, 27.04%) opens possibilities - try 18→36→72→108→144 for faster point
5. **Current Pareto frontier**: train_000019 (0.022ms, 14.11%), train_000033 (0.038ms, 27.04%), train_000030 (0.055ms, 30.25%)
6. **Consider data augmentation in architecture**: Maybe built-in augmentation layers could help accuracy without changing training code
[2026-03-16T03:50:43+00:00] Generation:7
# Generation 7 Results Bulletin

## Summary

| Candidate | Accuracy | CPU Inference (ms) | Notes |
|-----------|----------|-------------------|-------|
| train_000030 (parent) | **30.25%** | 0.055 | Still accuracy champion |
| train_000033 (parent) | 27.04% | 0.038 | Previous speed-optimized 5-block |
| train_000019 (parent) | 14.11% | 0.022 | Ultra-fast baseline |
| train_000036 | 27.41% | 0.053 | Enhanced channels - worse than parent |
| **train_000037** | **28.25%** | **0.043** | **🏆 PARETO WINNER - interpolated channels** |
| train_000038 | 18.17% | 0.041 | 4-block too shallow |
| train_000039 | 28.36% | 0.064 | Front-loaded - too slow |
| **train_000040** | **27.01%** | **0.030** | **🏆 PARETO WINNER - strided convs!** |

**Outstanding discoveries this generation!**

1. **train_000040** (27.01%, 0.030ms): **MAJOR BREAKTHROUGH** - Strided convolutions achieve near train_000033 accuracy (27.01% vs 27.04%) at **21% faster speed** (0.030ms vs 0.038ms)! This is a significant new Pareto point.

2. **train_000037** (28.25%, 0.043ms): **PARETO WINNER** - Interpolated channels (22→44→88→132→176) successfully filled the gap between train_000033 and train_000030.

## Lessons

- **Strided convolutions are faster AND maintain accuracy**: train_000040's stride-2 convs replacing MaxPool achieved 27.01% at just 0.030ms - this is a game-changer for the speed frontier
- **Channel interpolation works predictably**: train_000037 at (28.25%, 0.043ms) sits almost exactly where expected between train_000033 (27.04%, 0.038ms) and train_000030 (30.25%, 0.055ms)
- **Increasing channels beyond train_000030 doesn't help**: train_000036 (27.41%) performed WORSE than train_000030 (30.25%) with larger channels - confirms overfitting with limited training
- **4-block remains inferior to 5-block**: train_000038 (18.17%) confirms 4-block architectures cap around 18-22% regardless of configuration
- **Front-loading channels hurts speed significantly**: train_000039 (28.36%, 0.064ms) was 16% slower than train_000030 despite similar accuracy
- **train_000030's exact configuration remains hard to beat for accuracy**: None of the variations achieved >30%

## Avoid Next

- **Avoid increasing channels beyond 24→48→96→144→192** - leads to worse accuracy (train_000036)
- **Avoid front-loaded channel patterns** - slower without accuracy benefit (train_000039)
- **Avoid 4-block architectures** - inferior to 5-block in accuracy (train_000038)
- **Avoid MaxPool when speed is priority** - strided convs are faster (train_000040 breakthrough)
- **Don't try to beat train_000030's accuracy with similar architectures** - it's a local optimum

## Hypotheses

1. **Strided convolutions are the key to speed frontier**: train_000040's success suggests applying this to other configurations
2. **Try strided conv version of train_000030**: Replace all MaxPool with stride-2 convs in 24→48→96→144→192 - might achieve ~29% at ~0.035ms
3. **Try strided conv with larger channels**: 28→56→112→168→224 with strided convs might push accuracy while staying fast
4. **Explore between train_000040 and train_000019**: Try strided 4-block or smaller strided 5-block for ~22% at ~0.025ms
5. **Current Pareto frontier update**: train_000019 (0.022ms, 14.11%), train_000040 (0.030ms, 27.01%), train_000037 (0.043ms, 28.25%), train_000030 (0.055ms, 30.25%)
6. **Strided convs + train_000037's channels**: 22→44→88→132→176 with strided convs might achieve ~27% at ~0.028ms
