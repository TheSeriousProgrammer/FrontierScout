# researcher generation 2

## 1. user

```text
You are a Research LLM .
Generation: 2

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
  train_000011.py, train_000012.py, train_000013.py, train_000014.py, train_000015.py
- Only return candidate model/loss code; the evaluator implementation is external and fixed.
- Never do more than 5 tools calls ***

Parents:
Parent seed, metrics={accuracy=0.121, cpu_inference_ms=0.05058023828041769}, status=success
```python
from __future__ import annotations

import torch
import torch.nn as nn


class ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 160, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(160, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return ConvClassifier()


loss_fn = nn.CrossEntropyLoss()

```
Parent train_000005, metrics={accuracy=0.2694, cpu_inference_ms=0.06527344921991585}, status=success
```python
"""
Candidate 5: Ultra-minimal BatchNorm CNN (fastest possible while beating parent)

Inspiration: The parent is extremely fast (0.05ms) but only 12.1% accuracy.
This candidate aims to be the safest bet - minimal changes that should
reliably beat the parent on accuracy while keeping inference very fast.

Changes from parent:
- Added BatchNorm2d after each conv (the single most impactful change)
- Added one extra conv layer for more capacity
- Slightly wider final layer
- Kept model very small and simple for minimal inference overhead
- Uses bias=False with BatchNorm (standard practice)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FastConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model() -> nn.Module:
    return FastConvClassifier()


loss_fn = nn.CrossEntropyLoss()
```
Parent train_000006, metrics={accuracy=0.2956, cpu_inference_ms=0.13668382421982983}, status=success
```python
"""
Candidate 6: Wider 4-block CNN with hidden FC layer

Inspiration: train_000005 (Gen 0 winner, 26.9% acc, 0.065ms) proved that
a simple 4-block CNN with BatchNorm is the sweet spot. This candidate
tests whether slightly wider channels (48→96→192→384) and an additional
hidden FC layer (384→256→100) can boost accuracy for the 100-class task
without significantly hurting inference speed.

Changes from train_000005:
- Wider channels: 32→64→128→256 becomes 48→96→192→384
- Added hidden FC layer: 384→256→100 instead of direct 256→100
- Added ReLU + BatchNorm1d in the FC head for better gradient flow
- Kept same 4-block structure with MaxPool
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WiderConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(384, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return WiderConvClassifier()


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

Looking at the results so far:
- **train_000005** (0.269 acc, 0.065ms) - Pareto optimal for speed
- **train_000006** (0.296 acc, 0.137ms) - Pareto optimal for accuracy

Key insights from memory:
1. BatchNorm is essential
2. Simple 4-block CNN is the sweet spot
3. Hidden FC layer with BN1d helped accuracy (train_000006)
4. Width increases are expensive on inference
5. Double convs, stride-2, SE blocks, dropout all didn't help

Let me search for any recent tricks for fast CIFAR-100 training with simple CNNs.
```

### tool_calls
```json
[
  {
    "index": 0,
    "function": {
      "arguments": "{\"query\": \"fast CIFAR-100 training simple CNN tricks high accuracy few epochs 2024\", \"backend\": \"bing\", \"max_results\": 5}",
      "name": "web_search"
    },
    "id": "toolu_bdrk_01YFYM8hQFZZU5uANYdMynSe",
    "type": "function"
  },
  {
    "index": 1,
    "function": {
      "arguments": "{\"query\": \"CIFAR-100 small CNN architecture fast convergence batch normalization tricks\", \"backend\": \"bing\", \"max_results\": 5}",
      "name": "web_search"
    },
    "id": "toolu_bdrk_01SNeviG1CqMCdn1CpHXixV3",
    "type": "function"
  }
]
```

## 3. tool

```text
[{"title": "GitHub - moritzhambach/Image-Augmentation-in-Keras-CIFAR-10...", "url": "https://github.com/moritzhambach/Image-Augmentation-in-Keras-CIFAR-10-", "snippet": "Using image augmentation to reach 90.3%accuracyonCIFAR-10 in100epochswith asimpleCNN."}, {"title": "CIFAR-10 andCIFAR-100datasets", "url": "https://www.cs.toronto.edu/~kriz/cifar.html", "snippet": "TheCIFAR-100dataset. This dataset is just like the CIFAR-10, except it has 100 classes containing 600 images each. There are 500trainingimages and 100 testing images per class. The 100 classes in theCIFAR-100are grouped into 20 superclasses."}, {"title": "cifar10.ipynb - Colab", "url": "https://colab.research.google.com/github/AU-MaLeCI/diiP2024_SL_Solutions/blob/main/problems/cifar10.ipynb", "snippet": "#Trainthe model. total_step = len(train_loader). forepochin range(num_epochs): # For each batch in thetrainingdata. for i, (images, labels) in enumerate(train_loader)CIFAR100has different number of classes, but input images are compatible in shape."}, {"title": "NaN loss afterfewepochsof fine tuning ViT B16 on... - PyTorch Forums", "url": "https://discuss.pytorch.org/t/nan-loss-after-few-epochs-of-fine-tuning-vit-b16-on-smaller-datasets/196680", "snippet": "I am fine-tuning a pretrained ViT onCIFAR100(resizing to 224), thetrainingstarts out well with decreasing loss and decentaccuracy. But then suddenly the loss goes to NaN with theaccuracyequaling random guess."}, {"title": "Information-Theoretic Greedy Layer-wiseTrainingfor Traffic Sign...", "url": "https://arxiv.org/html/2510.27651v1", "snippet": "-epochsoftrainingcompared to the fullytrainednetwork. Ahighvalue in.We summarize the results on the CIFAR-10 andCIFAR-100datasets in Table 3. Our proposed method outperforms other layer-wisetrainingmethods and is the only one comparable to end-to-endtraining."}]
```

- tool_name: `web_search`

## 4. tool

```text
[{"title": "LeoTungAnh/CNN-CIFAR-100 - GitHub", "url": "https://github.com/LeoTungAnh/CNN-CIFAR-100", "snippet": "A simpleCNNmodel in Keras without transfer learning achieves 67% accuracy on test set ofCIFAR-100In this project, I develope someCNNmodels with various experiment showing benefits of following techniques: Increasing number of filters in convolution layers. Increasing number of convolution layers. Taking advantages of Dropout layers."}, {"title": "Performance Benchmarking of CNN Architectures for Fine-Grained Image ...", "url": "https://www.ijraset.com/research-paper/performance-benchmarking-of-cnn-architectures", "snippet": "Abstract Fine-grained image classification onsmall-resolution datasets, such asCIFAR-100, remains challenging given the high intra-class similarities and limited visual detail. To understand the different deep learning models dealing with such constraints, this work benchmarks three popularCNNarchitectures: ResNet-18, GoogLeNet, and EfficientNet, strictly under the same conditions. All ..."}, {"title": "PDFCIFAR100 Convolutional Model Based Classi\ufb01cation Benchma", "url": "https://junwoony.github.io/files/projects/10605.pdf", "snippet": "2 Methodology Fig.1 depicts our pipeline. We used torchvision.datasets to obtain theCIFAR100dataset. It was then preprocessed with steps such as visualization, preview andnormalization. We first used it to train and tune the pureCNNmodel. Networkarchitecture(see Fig.4 in Appendix) is fixed during this process, and we used Adam as the optimizer, cross-entropy loss as the loss function ..."}, {"title": "CIFAR-100 Image Classification using Custom CNN", "url": "https://app.readytensor.ai/publications/cifar-100-image-classification-using-custom-cnn-KYcaiUZe6Es5", "snippet": "This repository contains code for image classification on theCIFAR-100dataset using a custom-built Convolutional Neural Network (CNN)architecture. It also includes comparisons with various pretrained models such as ResNet-50, VGG-19, DenseNet-121, and EfficientNetB0."}, {"title": "CIFAR-10 and CIFAR-100 Datasets | vinuni-vishc/fedDCT | DeepWiki", "url": "https://deepwiki.com/vinuni-vishc/fedDCT/5.2-cifar-10-and-cifar-100-datasets", "snippet": "This document describes theCIFAR-10 andCIFAR-100dataset support in the FedDCT framework, including standard and non-IID data loading, transformation pipelines, and federated partitioning strategies"}]
```

- tool_name: `web_search`

## 5. assistant

```text
Let me look for specific techniques that help convergence speed with simple CNNs.
```

### tool_calls
```json
[
  {
    "index": 0,
    "function": {
      "arguments": "{\"query\": \"CIFAR-100 simple CNN 30% accuracy fast training tricks GELU ELU activation Mish 2024\", \"backend\": \"bing\", \"max_results\": 5}",
      "name": "web_search"
    },
    "id": "toolu_bdrk_012B1BuS38vXAvGqFrUoS6G7",
    "type": "function"
  }
]
```

## 6. tool

```text
[{"title": "GitHub - LeoTungAnh/CNN-CIFAR-100: 67% accuracy on test set of CIFAR ...", "url": "https://github.com/LeoTungAnh/CNN-CIFAR-100", "snippet": "AsimpleCNNmodel in Keras without transfer learning achieves 67%accuracyon test set ofCIFAR-100In this project, I develope someCNNmodels with various experiment showing benefits of following techniques: Increasing number of filters in convolution layers. Increasing number of convolution layers. Taking advantages of Dropout layers."}, {"title": "94% on CIFAR-10 in 3.29 Seconds on a Single GPU - arXiv.org", "url": "https://arxiv.org/html/2404.00498v2", "snippet": "CIFAR-10 is among the most widely used datasets in machine learning, facilitating thousands of research projects per year. To accelerate research and reduce the cost of experiments, we introducetrainingmethods forCIFAR-10 which reach 94%accuracyin 3.29 seconds, 95% in 10.4 seconds, and 96% in 46.3 seconds, when run on a single NVIDIA A100 GPU."}, {"title": "CNN on the CIFAR100 Data - GitHub Pages", "url": "https://ucla-econ-425t.github.io/2023winter/slides/10-nn/cifar100_cnn/cifar100_cnn.html", "snippet": "In this example, we train aCNN(convolution neural network) on theCIFAR100data set. Achieve testingaccuracy44.5% after30epochs. Random guess would have anaccuracyof about 1%. TheCIFAR100database is a large database of 32 \u00d7 32 color images that is commonly used fortrainingand testing machine learning algorithms. 50,000trainingimages, 10,000 testing images. 1 Prepare data Acquire ..."}, {"title": "GitHub - weiaicunzai/pytorch-cifar100: Practice on cifar100(ResNet ...", "url": "https://github.com/weiaicunzai/pytorch-cifar100", "snippet": "I didn't use anytrainingtricksto improve accuray, if you want to learn more abouttrainingtricks, please refer to my another repo, contains various commontrainingtricksand their pytorch implementations. I follow the hyperparameter settings in paper Improved Regularization of Convolutional Neural Networks with Cutout, which is init lr = 0.1 divide by 5 at 60th, 120th, 160th epochs, train ..."}, {"title": "94% on CIFAR-10 in 3.29 Seconds on a Single GPU - arXiv.org", "url": "https://arxiv.org/pdf/2404.00498", "snippet": "AbstractCIFAR-10 is among the most widely used datasets in machine learning, facilitating thousands of research projects per year. To accelerate research and reduce the cost of experiments, we introducetrainingmethods forCIFAR-10 which reach 94%accuracyin 3.29 seconds, 95% in 10.4 seconds, and 96% in 46.3 seconds, when run on a single NVIDIA A100 GPU. As one factor contributing to these ..."}]
```

- tool_name: `web_search`

## 7. assistant

```text
Let me check the fast CIFAR-10 paper for architecture insights that might transfer:
```

### tool_calls
```json
[
  {
    "index": 0,
    "function": {
      "arguments": "{\"url\": \"https://ar5iv.labs.arxiv.org/html/2404.00498\", \"timeout_seconds\": 30}",
      "name": "webfetch"
    },
    "id": "toolu_bdrk_012AaT18wYTB4qUqxefXDNAZ",
    "type": "function"
  }
]
```

## 8. tool

```text
{"markdown": "[2404.00498] 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\n\n\n\n94% on CIFAR-10 in 3.29 Seconds on a Single GPU\n===============================================\n\nKeller Jordan\n  \nkjordan4077@gmail.com\n\n###### Abstract\n\nCIFAR-10 is among the most widely used datasets in machine learning, facilitating thousands of research projects per year.\nTo accelerate research and reduce the cost of experiments, we introduce training methods for CIFAR-10 which reach 94% accuracy in 3.29 seconds, 95% in 10.4 seconds, and 96% in 46.3 seconds, when run on a single NVIDIA A100 GPU.\nAs one factor contributing to these training speeds, we propose a derandomized variant of horizontal flipping augmentation, which we show improves over the standard method in every case where flipping is beneficial over no flipping at all.\nOur code is released at <https://github.com/KellerJordan/cifar10-airbench>.\n\n1 Introduction\n--------------\n\nCIFAR-10\u00a0(Krizhevsky et\u00a0al., [2009](#bib.bib14)) is one of the most popular datasets in machine learning, facilitating thousands of research projects per year111<https://paperswithcode.com/datasets>.\nResearch can be accelerated and the cost of experiments reduced if the speed at which it is possible to train neural networks on CIFAR-10 is improved.\nIn this paper we introduce a training method which reaches 94% accuracy in 3.29 seconds on a single NVIDIA A100 GPU, which is a 1.9\u00d71.9\\times improvement over the prior state-of-the-art\u00a0(tysam-code, [2023](#bib.bib23)).\nTo support scenarios where higher performance is needed, we additionally develop methods targeting 95% and 96% accuracy. We release the following methods in total.\n\n1. 1.\n\n   [airbench94\\_compiled.py](https://github.com/KellerJordan/cifar10-airbench/blob/04512094b7341d95ed02f697c5f5db404556137e/airbench94_compiled.py): 94.01% accuracy in 3.29 seconds (3.6\u00d710143.6superscript10143.6\\times 10^{14} FLOPs).\n2. 2.\n\n   [airbench94.py](https://github.com/KellerJordan/cifar10-airbench/blob/04512094b7341d95ed02f697c5f5db404556137e/airbench94.py): 94.01% accuracy in 3.83 seconds (3.6\u00d710143.6superscript10143.6\\times 10^{14} FLOPs).\n3. 3.\n\n   [airbench95.py](https://github.com/KellerJordan/cifar10-airbench/blob/04512094b7341d95ed02f697c5f5db404556137e/airbench95.py): 95.01% accuracy in 10.4 seconds (1.4\u00d710151.4superscript10151.4\\times 10^{15} FLOPs).\n4. 4.\n\n   [airbench96.py](https://github.com/KellerJordan/cifar10-airbench/blob/04512094b7341d95ed02f697c5f5db404556137e/airbench96.py): 96.05% accuracy in 46.3 seconds (7.2\u00d710157.2superscript10157.2\\times 10^{15} FLOPs).\n\nAll runtimes are measured on a single NVIDIA A100.\nWe note that the first two scripts are mathematically equivalent (*i.e.*, yield the same distribution of trained networks), and differ only in that the first uses torch.compile to improve GPU utilization. It is intended for experiments where many networks are trained at once in order to amortize the one-time compilation cost.\nThe non-compiled airbench94 variant can be easily installed and run using the following command.\n\n[\u2b07](data:text/plain;base64,cGlwIGluc3RhbGwgYWlyYmVuY2gKcHl0aG9uIC1jICJpbXBvcnQgYWlyYmVuY2ggYXMgYWI7IGFiLndhcm11cDk0KCk7IGFiLnRyYWluOTQoKSI=)\n\n1pip install airbench\n\n2python -c \"import airbench as ab; ab.warmup94(); ab.train94()\"\n\nOne motivation for the development of these training methods is that they can accelerate the experimental iteration time of researchers working on compatible projects involving CIFAR-10. Another motivation is that they can decrease the cost of projects involving a massive number of trained networks. One example of such a project is Ilyas et\u00a0al. ([2022](#bib.bib9)), a study on data attribution which used 3 million trained networks to demonstrate that the outputs of a trained neural network on a given test input follow an approximately linear function of the vector of binary choices of which examples the model was trained on. Another example is Jordan ([2023](#bib.bib12)), a study on training variance which used 180 thousand trained networks to show that standard trainings have little variance in performance on their test-distributions. These studies were based on trainings which reach 93% in 34 A100-seconds and 94.4% in 72 A100-seconds, respectively. The training methods we introduce in this paper make it possible to replicate these studies, or conduct similar ones, with fewer computational resources.\n\nFast training also enables the rapid accumulation of statistical significance for subtle hyperparameter comparisons. For example, if changing a given hyperparameter subtly improves mean CIFAR-10 accuracy by 0.02% compared to a baseline, then (assuming a typical 0.14% standard deviation between runs\u00a0(Jordan, [2023](#bib.bib12))) we will need on average N=133\ud835\udc41133N=133 runs of training to confirm the improvement at a statistical significance of p=0.05\ud835\udc5d0.05p=0.05.\nFor a standard 5-minute ResNet-18 training this will take 11.1 GPU-hours; airbench94 shrinks this to a more convenient time of 7.3 minutes.\n\nOur work builds on prior training speed projects. We utilize a modified version of the network, initialization, and optimizer from tysam-code ([2023](#bib.bib23)), as well as the optimization tricks and frozen patch-whitening layer from Page ([2019](#bib.bib18)); tysam-code ([2023](#bib.bib23)). The final \u223csimilar-to\\sim10% of our speedup over prior work is obtained from a novel improvement to standard horizontal flipping augmentation\u00a0(Figure\u00a0[1](#S1.F1 \"Figure 1 \u2023 1 Introduction \u2023 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\"), Section\u00a0[3.6](#S3.SS6 \"3.6 Alternating flip \u2023 3 Methods \u2023 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\"), Section\u00a0[5.2](#S5.SS2 \"5.2 Does alternating flip generalize? \u2023 5 Experiments \u2023 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\")).\n\n![Refer to caption](/html/2404.00498/assets/figures/random_flip.png)\n\n![Refer to caption](/html/2404.00498/assets/figures/alternating_flip.png)\n\nFigure 1: Alternating flip.\nIn computer vision we typically train neural networks using random horizontal flipping augmentation, which flips each image with 50% probability per epoch.\nThis results in some images being redundantly flipped the same way for many epochs in a row.\nWe propose\u00a0(Section\u00a0[3.6](#S3.SS6 \"3.6 Alternating flip \u2023 3 Methods \u2023 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\")) to flip images in a deterministically alternating manner after the first epoch, avoiding this redundancy and speeding up training.\n\n2 Background\n------------\n\nOur objective is to develop a training method which reaches 94% accuracy on the CIFAR-10 test-set in the shortest possible amount of time. Timing begins when the method is first given access to training data, and ends when it produces test-set predictions. The method is considered valid if its mean accuracy over repeated runs is at least 94%.\n\nWe chose the goal of 94% accuracy because this was the target used by the CIFAR-10 track of the 2017-2020 Stanford DAWNBench training speed competition\u00a0(Coleman et\u00a0al., [2017](#bib.bib3)), as well as more recent work\u00a0(tysam-code, [2023](#bib.bib23)). The final winning DAWNBench submission reached 94% in 10 seconds on 8 V100s\u00a0(Serrano et\u00a0al., [2019](#bib.bib20)) (\u224832absent32\\approx 32 A100-seconds), using a modified version of Page ([2019](#bib.bib18)), which itself runs in 26 V100-seconds (\u224810.4absent10.4\\approx 10.4 A100-seconds). The prior state-of-the-art is tysam-code ([2023](#bib.bib23)) which attains 94% in 6.3 A100-seconds. As another motivation for the goal, 94% is the level of human accuracy reported by Karpathy ([2011](#bib.bib13)).\n\nWe note the following consequences of how the method is timed. First, it is permitted for the program to begin by executing a run using dummy data in order to \u201cwarm up\u201d the GPU, since timing begins when the training data is first accessed. This is helpful because otherwise the first run of training is typically a bit slower. Additionally, arbitrary test-time augmentation (TTA) is permitted. TTA improves the performance of a trained network by running it on multiple augmented views of each test input. Prior works\u00a0(Page, [2019](#bib.bib18); Serrano et\u00a0al., [2019](#bib.bib20); tysam-code, [2023](#bib.bib23)) use horizontal flipping TTA; we use horizontal flipping and two extra crops. Without any TTA our three training methods attain 93.2%, 94.4%, and 95.6% mean accuracy respectively.\n\nThe CIFAR-10 dataset contains 60,000 32x32 color images, each labeled as one of ten classes. It is divided into a training set of 50,000 images and a validation set of 10,000 images.\nAs a matter of historical interest, we note that in 2011 the state-of-the-art accuracy on CIFAR-10 was 80.5%\u00a0(Cire\u015fan et\u00a0al., [2011](#bib.bib2)), using a training method which consumes 26\u00d726\\times more FLOPs than airbench94.\nTherefore, the progression from 80.5% in 2011 to the 94% accuracy of airbench94 can be attributed entirely to algorithmic progress rather than compute scaling.\n\n3 Methods\n---------\n\n### 3.1 Network architecture and baseline training\n\nWe train a convolutional network with a total of 1.97 million parameters, following tysam-code ([2023](#bib.bib23)) with a few small changes. It contains seven convolutions with the latter six being divided into three blocks of two. The precise architecture is given as simple PyTorch code in Section\u00a0[A](#A1 \"Appendix A Network architecture \u2023 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\"); in this section we offer some comments on the main design choices.\n\nThe network is VGG\u00a0(Simonyan & Zisserman, [2014](#bib.bib21))-like in the sense that its main body is composed entirely of 3x3 convolutions and 2x2 max-pooling layers, alongside BatchNorm\u00a0(Ioffe & Szegedy, [2015](#bib.bib10)) layers and activations. Following tysam-code ([2023](#bib.bib23)) the first layer is a 2x2 convolution with no padding, causing the shape of the internal feature maps to be 31x31 \u2192 15x15 \u2192 7x7 \u2192 3x3 rather than the more typical 32x32 \u2192 16x16 \u2192 8x8 \u2192 4x4, resulting in a slightly more favorable tradeoff between throughput and performance. We use GELU\u00a0(Hendrycks & Gimpel, [2016](#bib.bib8)) activations.\n\nFollowing Page ([2019](#bib.bib18)); tysam-code ([2023](#bib.bib23)), we disable the biases of convolutional and linear layers, and disable the affine scale parameters of BatchNorm layers. The output of the final linear layer is scaled down by a constant factor of 1/9.\nRelative to tysam-code ([2023](#bib.bib23)), our network architecture differs only in that we decrease the number of output channels in the third block from 512 to 256, and we add learnable biases to the first convolution.\n\nAs our baseline, we train using Nesterov SGD at batch size 1024, with a label smoothing rate of 0.2. We use a triangular learning rate schedule which starts at 0.2\u00d70.2\\times the maximum rate, reaches the maximum at 20% of the way through training, and then decreases to zero. For data augmentation we use random horizontal flipping alongside 2-pixel random translation. For translation we use reflection padding\u00a0(Zagoruyko & Komodakis, [2016](#bib.bib25)) which we found to be better than zero-padding. Note that what we call 2-pixel random translation is equivalent to padding with 2 pixels and then taking a random 32x32 crop. During evaluation we use horizontal flipping test-time augmentation, where the network is run on both a given test image and its mirror and inferences are made based on the average of the two outputs. With optimized choices of learning rate, momentum, and weight decay, this baseline training configuration yields 94% mean accuracy in 45 epochs taking 18.3 A100-seconds.\n\n### 3.2 Frozen patch-whitening initialization\n\nFollowing Page ([2019](#bib.bib18)); tysam-code ([2023](#bib.bib23)) we initialize the first convolutional layer as a patch-whitening transformation. The layer is a 2x2 convolution with 24 channels. Following tysam-code ([2023](#bib.bib23)) the first 12 filters are initialized as the eigenvectors of the covariance matrix of 2x2 patches across the training distribution, so that their outputs have identity covariance matrix. The second 12\n\n![Refer to caption](/html/2404.00498/assets/figures/whiten_patches.png)\n\n\nFigure 2: The first layer\u2019s weights after whitening initialization\u00a0(tysam-code, [2023](#bib.bib23); Page, [2019](#bib.bib18))\n\nfilters are\ninitialized as the negation of the first 12, so that input information is preserved through the activation which follows.\nFigure\u00a0[2](#S3.F2 \"Figure 2 \u2023 3.2 Frozen patch-whitening initialization \u2023 3 Methods \u2023 94% on CIFAR-10 in 3.29 Seconds on a Single GPU\") shows the result. We do not update this layer\u2019s weights during training.\n\nDeparting from tysam-code ([2023](#bib.bib23)), we add learnable biases to this layer, yielding a small performance boost. The biases are trained for 3 epochs, after which we disable their gradient to increase backward-pass throughput, which improves training speed without reducing accuracy. We also obtain a slight performance boost relative to tysam-code ([2023](#bib.bib23)) by reducing the constant added to the eigenvalues during calculation of the patch-whitening initialization for the purpose of preventing numerical issues in the case of a singular patch-covariance matrix.\n\nPatch-whitening initialization is the single most impactful feature. Adding it to the baseline more than doubles training speed so that we reach 94% accuracy in 21 epochs taking 8.0 A100-seconds.\n\n### 3.3 Identity initialization\n\ndirac: We initialize all convolutions after the first as partial identity transforms. That is, for a convolution with M\ud835\udc40M input channels and N\u2265M\ud835\udc41\ud835\udc40N\\geq M outputs, we initialize its first M\ud835\udc40M filters to an identity transform of the input, and leave the remaining N\u2212M\ud835\udc41\ud835\udc40N-M to their default initialization. In PyTorch code, this amounts to running torch.nn.init.dirac\\_(w[:w.size(1)]) on the weight w of each convolutional layer. This method partially follows tysam-code ([2023](#bib.bib23)), which used a more complicated scheme where the identity weights are mixed in with the original initialization, which we did not find to be more performant. With this feature added, training attains 94% accuracy in 18 epochs taking 6.8 A100-seconds.\n\n### 3.4 Optimization tricks\n\nscalebias: We increase the learning rate for the learnable biases of all BatchNorm layers by a factor of 64\u00d764\\times, following Page ([2019](#bib.bib18)); tysam-code ([2023](#bib.bib23)). With this feature added, training reaches 94% in 13.5 epochs taking 5.1 A100-seconds.\n\nlookahead: Following tysam-code ([2023](#bib.bib23)), we use Lookahead\u00a0(Zhang et\u00a0al., [2019](#bib.bib26)) optimization. We note that Lookahead has also been found effective in prior work on training speed for ResNet-18\u00a0(Moreau et\u00a0al., [2022](#bib.bib16)).\nWith this feature added, training reaches 94% in 12.0 epochs taking 4.6 A100-seconds.\n\n### 3.5 Multi-crop evaluation\n\nmulticrop: To generate predictions, we run the trained network on six augmented views of each test image: the unmodified input, a versi", "truncated": true, "original_chars": 102227, "returned_chars": 15000}
```

- tool_name: `webfetch`

## 9. assistant

```text
Very interesting! Key insights from the fast CIFAR-10 paper:
1. **GELU activations** instead of ReLU
2. **Dirac (identity) initialization** for conv layers
3. **Patch whitening** for first layer
4. **Label smoothing 0.2** (though our memory says it hurt - but maybe it helps with the right architecture)
5. **BatchNorm without affine scale** (only bias)

Now let me plan my 5 candidates strategically:

## Strategy for Generation 2

**Pareto front to beat:**
- train_000005: 0.269 acc, 0.065ms (speed champion)
- train_000006: 0.296 acc, 0.137ms (accuracy champion)

I need candidates that either:
1. Beat train_000005 on BOTH metrics (very hard)
2. Beat train_000006 on accuracy while keeping reasonable speed
3. Find new Pareto-optimal points between them

### Candidate Plans:

**train_000011** - "FC Head on Original Width": Test the hypothesis that the FC head with BN1d was the key insight from train_000006, not the width. Keep train_000005's width (32→64→128→256) but add the FC head (256→192→100). Should be faster than train_000006 but possibly similar accuracy.

**train_000012** - "GELU + Dirac Init + FC Head": Inspired by the fast CIFAR-10 paper, use GELU activations and Dirac initialization for conv layers. Keep moderate width. These techniques are specifically designed for fast convergence.

**train_000013** - "Wider train_000006 with GELU": Push accuracy further by going wider (64→128→256→512) with GELU activations and FC head. Accept ~0.2ms inference for higher accuracy.

**train_000014** - "Ultra-fast with tiny FC head": Try to beat train_000005 on both metrics by keeping the exact same conv backbone but adding a tiny bottleneck FC (256→64→100) which might improve accuracy with negligible inference cost.

**train_000015** - "5-block CNN with moderate width": Add a 5th conv block at the end (before global pool) with train_000006's moderate widths. The 5th block at 4x4→2x2 adds minimal compute but might help feature extraction.

---

### FILE: train_000011.py

```python
"""
Candidate 11: FC Head on Original Width (train_000005 backbone + train_000006 head)

Inspiration: train_000005 (0.269 acc, 0.065ms) is the speed champion with
32→64→128→256 channels. train_000006 (0.296 acc, 0.137ms) got best accuracy
with wider 48→384 channels AND an FC hidden layer head.

Hypothesis: The FC head with BN1d was the key insight from train_000006,
not just the width increase. By adding the FC head to train_000005's
original-width backbone, we can get most of the accuracy gain while
keeping inference much closer to 0.065ms.

Changes from train_000005:
- Added hidden FC layer: 256→192→100 with BN1d + ReLU (instead of direct 256→100)
- Kept original width (32→64→128→256) for speed
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FCHeadConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Linear(192, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FCHeadConvClassifier()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000012.py

```python
"""
Candidate 12: GELU activations + Dirac-style init + FC Head

Inspiration: The "94% on CIFAR-10 in 3.29s" paper (arXiv 2404.00498) uses
GELU activations and Dirac (identity) initialization for conv layers to
dramatically speed up convergence. These techniques are specifically designed
for fast training and should help in our short training budget.

Using train_000006's proven wider architecture (48→96→192→384) but replacing
ReLU with GELU and adding Dirac initialization for conv layers after the first.

Changes from train_000006:
- GELU activations instead of ReLU (smoother gradients, better convergence)
- Dirac initialization for conv layers (identity-like init for faster convergence)
- Kept the proven wider channels + FC head structure
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GELUConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(48, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(96, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(192, 384, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(384, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 100),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Dirac init for conv layers where possible
                if m.weight.size(1) <= m.weight.size(0):
                    try:
                        nn.init.dirac_(m.weight)
                    except Exception:
                        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return GELUConvClassifier()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000013.py

```python
"""
Candidate 13: Wider CNN pushing for maximum accuracy

Inspiration: train_000006 showed that wider channels (48→384) + FC head
reached 29.6% accuracy. This candidate pushes width further to see if
we can break 30%+ accuracy. We accept slightly higher inference time
(targeting ~0.2ms) in exchange for better accuracy.

Changes from train_000006:
- Even wider channels: 64→128→256→512 (vs 48→96→192→384)
- Larger FC head: 512→384→100
- Added dropout 0.05 before final linear (very light, shouldn't hurt convergence)
- GELU activations for potentially better convergence
"""
from __future__ import annotations

import torch
import torch.nn as nn


class WiderGELUClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(384, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return WiderGELUClassifier()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000014.py

```python
"""
Candidate 14: Ultra-fast with tiny FC bottleneck head

Inspiration: train_000005 (0.269 acc, 0.065ms) is the speed champion.
The goal is to beat it on BOTH metrics - same or better accuracy with
same or better inference speed. This is the hardest target.

Strategy: Keep the EXACT same conv backbone as train_000005 (32→64→128→256)
but replace the direct 256→100 linear with a tiny bottleneck head.
The bottleneck (256→64→100) has fewer total params than 256→100 (25.6K)
vs (256*64 + 64*100 = 16.4K + 6.4K = 22.8K), so it's actually smaller!
But it adds a nonlinearity which may help discrimination.

Changes from train_000005:
- Replaced nn.Linear(256, 100) with bottleneck: 256→64→100 with BN1d+ReLU
- Total classifier params reduced from 25,700 to 22,964
- Extra nonlinearity may help 100-class discrimination
- Should have nearly identical or slightly better inference speed
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FastBottleneckClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> global pool
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FastBottleneckClassifier()


loss_fn = nn.CrossEntropyLoss()
```

### FILE: train_000015.py

```python
"""
Candidate 15: 5-block CNN with GELU and FC head (moderate width)

Inspiration: Previous experiments showed that depth hurts with double convs
per block, but we haven't tried adding a SINGLE additional block at the end.
A 5th block operating on 4x4→2x2 spatial resolution adds very minimal compute
(only 2x2 feature maps) but gives an extra level of abstraction.

Combined with GELU activations (from the fast CIFAR-10 paper) and the proven
FC head from train_000006.

Width is kept moderate (40→80→160→320→320) to balance speed and accuracy.
The 5th block at 2x2 spatial is extremely cheap computationally.

Changes from train_000006:
- Added 5th conv block at low spatial resolution (very cheap)
- GELU activations
- Slightly adjusted widths (40→80→160→320→320)
- 5th block adds capacity at negligible compute cost
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FiveBlockClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(40, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(80, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 4: 4x4 -> 2x2
            nn.Conv2d(160, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.MaxPool2d(2),

            # Block 5: 2x2 -> global pool (extremely cheap at 2x2 spatial)
            nn.Conv2d(320, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(320, 224, bias=False),
            nn.BatchNorm1d(224),
            nn.GELU(),
            nn.Linear(224, 100),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> nn.Module:
    return FiveBlockClassifier()


loss_fn = nn.CrossEntropyLoss()
```
```

## 10. user

```text
Evaluation Outcomes: 
<?xml version="1.0" ?>
<trial>
  <trial_id>g002_t001_train_000011</trial_id>
  <generation>2</generation>
  <candidate_name>train_000011</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000011.py</candidate_file>
  <parent_names>
    <item>seed</item>
    <item>train_000005</item>
    <item>train_000006</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2929</score>
  <metric_values>{'accuracy': 0.2929, 'cpu_inference_ms': 0.06406919140644618}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:56:01+00:00</created_at>
  <completed_at>2026-03-16T03:56:04+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g002_t002_train_000012</trial_id>
  <generation>2</generation>
  <candidate_name>train_000012</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000012.py</candidate_file>
  <parent_names>
    <item>seed</item>
    <item>train_000005</item>
    <item>train_000006</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2538</score>
  <metric_values>{'accuracy': 0.2538, 'cpu_inference_ms': 0.14754456250187786}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:56:04+00:00</created_at>
  <completed_at>2026-03-16T03:56:07+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g002_t003_train_000013</trial_id>
  <generation>2</generation>
  <candidate_name>train_000013</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000013.py</candidate_file>
  <parent_names>
    <item>seed</item>
    <item>train_000005</item>
    <item>train_000006</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2909</score>
  <metric_values>{'accuracy': 0.2909, 'cpu_inference_ms': 0.21615034374988795}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:56:07+00:00</created_at>
  <completed_at>2026-03-16T03:56:10+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g002_t004_train_000014</trial_id>
  <generation>2</generation>
  <candidate_name>train_000014</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000014.py</candidate_file>
  <parent_names>
    <item>seed</item>
    <item>train_000005</item>
    <item>train_000006</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.2139</score>
  <metric_values>{'accuracy': 0.2139, 'cpu_inference_ms': 0.06480485546944692}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:56:10+00:00</created_at>
  <completed_at>2026-03-16T03:56:13+00:00</completed_at>
</trial>

<?xml version="1.0" ?>
<trial>
  <trial_id>g002_t005_train_000015</trial_id>
  <generation>2</generation>
  <candidate_name>train_000015</candidate_name>
  <candidate_file>/home/captain-america/Programming/GenerativeFrontierScoutResearch/runs/cifar100_calibrate_openrouter_anthropic_claude-opus-4.6/candidates/train_000015.py</candidate_file>
  <parent_names>
    <item>seed</item>
    <item>train_000005</item>
    <item>train_000006</item>
  </parent_names>
  <status>TrialStatus.SUCCESS</status>
  <score>0.3104</score>
  <metric_values>{'accuracy': 0.3104, 'cpu_inference_ms': 0.11884543359386157}</metric_values>
  <error_summary/>
  <retries>0</retries>
  <created_at>2026-03-16T03:56:13+00:00</created_at>
  <completed_at>2026-03-16T03:56:16+00:00</completed_at>
</trial>


In a bulletin Markdown Structure Return your analysis for the following sections.
Sections:
    Summary (generation summary)
    Lessons (lessons leant)
    Avoid Next (what to avoid in the coming future)
    Hypotheses (Your Hypotheses)
The notes which you share right now will be concatenated to your memory in the next generation run (to avoid context blow up)
```

## 11. assistant

```text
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
```
