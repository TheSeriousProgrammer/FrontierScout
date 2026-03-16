from __future__ import annotations

import argparse
import importlib.util
import os
import time
from pathlib import Path
from typing import Any, Callable, cast

import torch
import torch.nn as nn
from dotenv import load_dotenv
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from autopareto import AutoParetoStudy, MetricDirection, MetricSpec, StudySettings


BENCHMARK_MODELS = [
    "openai/gpt-5.3-codex",
    # "openai/gpt-5.2-codex",
    "openrouter/z-ai/glm-5",
    "openai/gpt-5.1-codex-max",
    # "openrouter/moonshotai/kimi-k2-thinking",
    "openrouter/google/gemini-3.1-pro-preview",
    "openrouter/anthropic/claude-opus-4.5",
    "openrouter/anthropic/claude-opus-4.6",
    # "openrouter/anthropic/claude-sonnet-4.5",
    "openrouter/x-ai/grok-code-fast-1",
]


def load_candidate(
    candidate_path: Path,
) -> tuple[Callable[[], nn.Module], Callable[..., Any]]:
    spec = importlib.util.spec_from_file_location(
        "candidate_module", str(candidate_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load candidate from {candidate_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (
        cast(Callable[[], nn.Module], module.build_model),
        cast(Callable[..., Any], module.loss_fn),
    )


def sample_subset(dataset, size: int, seed: int) -> Subset:
    count = min(size, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def evaluate(candidate_path: Path, full_eval: bool = False) -> dict[str, float]:
    build_model, loss_fn = load_candidate(candidate_path)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ]
    )
    train_set = datasets.CIFAR100(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = datasets.CIFAR100(
        root="./data", train=False, download=True, transform=transform
    )

    batch_size = 128
    if not full_eval:
        quick_size = batch_size * 5
        train_set = sample_subset(train_set, quick_size, seed=44)
        test_set = sample_subset(test_set, quick_size, seed=45)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(
        test_set, batch_size=256 if full_eval else batch_size, shuffle=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.size(0))
    accuracy = correct / max(total, 1)

    cpu_model = model.to("cpu").eval()
    total_seconds = 0.0
    total_samples = 0
    with torch.no_grad():
        for i, (x, _) in enumerate(test_loader):
            x = x.to("cpu")
            if i == 0:
                _ = cpu_model(x)
                continue
            start = time.perf_counter()
            _ = cpu_model(x)
            total_seconds += time.perf_counter() - start
            total_samples += int(x.size(0))
            if i == 1:
                break
    cpu_inference_ms = (
        0.0 if total_samples == 0 else (total_seconds * 1000.0 / total_samples)
    )

    return {"accuracy": accuracy, "cpu_inference_ms": cpu_inference_ms}


def evaluate_fn(candidate_path: Path) -> dict[str, float]:
    return evaluate(candidate_path, full_eval=True)


def quick_evaluate_fn(candidate_path: Path) -> dict[str, float]:
    return evaluate(candidate_path, full_eval=False)


def make_study(
    model_name: str, generations: int, repeat_eval: int, full_eval: bool, verbose: bool
) -> AutoParetoStudy:
    evaluator = evaluate_fn if full_eval else quick_evaluate_fn
    settings = StudySettings(
        study_name=f"cifar100_calibrate_{model_name.replace('/', '_')}",
        seed_file="examples/cifar100/model_loss.py",
        evaluate_fn=evaluator,
        metrics=[
            MetricSpec(
                metric_name="accuracy",
                metric_description="Accuracy on CIFAR-100 (on a small subset after training on a small subset)"
                if not full_eval
                else "Accuracy on CIFAR-100",
                metric_direction=MetricDirection.maximize,
            ),
            MetricSpec(
                metric_name="cpu_inference_ms",
                metric_description="CPU inference milliseconds per sample",
                metric_direction=MetricDirection.minimize,
            ),
        ],
        generations=generations,
        candidates_per_generation=5,
        parent_pool_size=6,
        parent_sample_size=3,
        parent_temperature=0.1,
        repeat_eval=repeat_eval,
        max_fix_retries=1,
        experiments_recent_entries=8,
        verbose=verbose,
        research_model=model_name,
        summarizer_model=model_name,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        llm_api_key=os.getenv("LLM_API_KEY"),
    )
    return AutoParetoStudy(settings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-100 AutoPareto example")
    parser.add_argument(
        "--benchmark", action="store_true", help="Run all benchmark models"
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--repeat-eval", type=int, default=3)
    parser.add_argument("--full-eval", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    models = (
        BENCHMARK_MODELS
        if args.benchmark
        else [args.model or os.getenv("AUTOPARETO_MODEL", "openai/gpt-5.3-codex")]
    )

    for model_name in models:
        print(f"\n=== CIFAR-100 | {model_name} ===")
        study = make_study(
            model_name, args.generations, args.repeat_eval, args.full_eval, args.verbose
        )
        trials = study.optimize()
        successful = [t for t in trials if t.status.value == "success"]
        frontier = study.best_trials(successful)
        print(f"Frontier size: {len(frontier)}")
        for t in frontier:
            print(f"- {t.candidate_name}: {t.metric_values}")


if __name__ == "__main__":
    main()
