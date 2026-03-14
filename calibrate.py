from __future__ import annotations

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


LR = 1e-3
BATCH_SIZE = 128
OPTIMIZER = "adam"
EPOCHS = 1


def _load_candidate_module(model_path: Path):
    spec = importlib.util.spec_from_file_location("candidate_module", str(model_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_candidate_api(
    model_path: Path,
) -> tuple[Callable[[], nn.Module], Callable[..., Any]]:
    module = _load_candidate_module(model_path)
    build_model = cast(
        Callable[[], nn.Module] | None, getattr(module, "build_model", None)
    )
    if not callable(build_model):
        raise ValueError("Candidate must define callable build_model()")
    loss = cast(Callable[..., Any] | None, getattr(module, "loss_fn", None))
    if not callable(loss):
        raise ValueError("Candidate must define callable loss_fn")
    return build_model, loss


def _build_model_or_raise(build_model_fn: Callable[[], nn.Module]) -> nn.Module:
    model = build_model_fn()
    if not isinstance(model, nn.Module):
        raise TypeError("build_model() must return torch.nn.Module")
    return model


def _make_optimizer(name: str, params, lr: float):
    lowered = name.lower()
    if lowered == "adam":
        return torch.optim.Adam(params, lr=lr)
    if lowered == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if lowered == "adamw":
        return torch.optim.AdamW(params, lr=lr)
    raise ValueError(f"Unsupported optimizer: {name}")


def _compute_accuracy(model, test_loader, device: str) -> float:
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
    return correct / max(total, 1)


def _compute_cpu_inference_ms_per_sample(model, test_loader) -> float:
    cpu_model = model.to("cpu")
    cpu_model.eval()

    warmup_done = False
    total_seconds = 0.0
    total_samples = 0
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to("cpu")
            if not warmup_done:
                _ = cpu_model(x)
                warmup_done = True
                continue
            start = time.perf_counter()
            _ = cpu_model(x)
            end = time.perf_counter()
            total_seconds += end - start
            total_samples += int(x.size(0))

    if total_samples == 0:
        return 0.0
    return (total_seconds * 1000.0) / float(total_samples)


def _evaluate_with_builder(
    build_model_fn: Callable[[], nn.Module],
    loss_fn: Callable[..., Any],
    train_set,
    test_set,
    test_batch_size: int,
) -> dict[str, float]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_model_or_raise(build_model_fn).to(device)

    torch.manual_seed(42)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    torch.manual_seed(42)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=True)

    optimizer = _make_optimizer(OPTIMIZER, model.parameters(), LR)
    model.train()
    for _ in range(EPOCHS):
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

    accuracy = _compute_accuracy(model, test_loader, device)
    cpu_inference_ms = _compute_cpu_inference_ms_per_sample(model, test_loader)
    return {"accuracy": accuracy, "cpu_inference_ms": cpu_inference_ms}


def evaluate_fn(candidate_path: Path) -> dict[str, float]:
    build_model_fn, loss_fn = _load_candidate_api(candidate_path)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    train_set = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )
    return _evaluate_with_builder(
        build_model_fn=build_model_fn,
        loss_fn=loss_fn,
        train_set=train_set,
        test_set=test_set,
        test_batch_size=256,
    )


def _sample_subset(dataset, sample_size: int, seed: int) -> Subset:
    count = min(sample_size, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def quick_evaluate_fn(candidate_path: Path) -> dict[str, float]:
    build_model_fn, loss_fn = _load_candidate_api(candidate_path)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    train_set = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    sample_size = BATCH_SIZE * 10
    quick_train_set = _sample_subset(train_set, sample_size=sample_size, seed=42)
    quick_test_set = _sample_subset(test_set, sample_size=sample_size, seed=43)
    return _evaluate_with_builder(
        build_model_fn=build_model_fn,
        loss_fn=loss_fn,
        train_set=quick_train_set,
        test_set=quick_test_set,
        test_batch_size=BATCH_SIZE,
    )


def main() -> None:
    load_dotenv()
    model_name = os.getenv("AUTOPARETO_MODEL", "openai/gpt-5.1-codex-mini")

    settings = StudySettings(
        study_name="cifar10_calibrate7",
        seed_file="examples/cifar10/model_loss.py",
        evaluate_fn=quick_evaluate_fn,
        metrics=[
            MetricSpec(
                metric_name="accuracy",
                metric_description="Accuracy on a small subset of CIFAR-10",
                metric_direction=MetricDirection.maximize,
            ),
            MetricSpec(
                metric_name="cpu_inference_ms",
                metric_description="CPU inference latency in milliseconds per sample on evaluation subset",
                metric_direction=MetricDirection.minimize,
            ),
        ],
        generations=10,
        candidates_per_generation=5,
        parent_pool_size=6,
        parent_sample_size=3,
        parent_temperature=0.1,
        repeat_eval=3,
        max_fix_retries=1,
        experiments_recent_entries=8,
        rolling_lessons_max_lines=40,
        verbose=True,
        research_model=model_name,
        summarizer_model=model_name,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        llm_api_key=os.getenv("LLM_API_KEY"),
    )

    study = AutoParetoStudy(settings)
    trials = study.optimize()

    successes = [
        t for t in trials if t.status.value == "success" and t.score is not None
    ]
    if not successes:
        print("No successful trials")
        return
    best = study.best_trials(successes)
    if not best:
        print("No best trials available")
        return
    top = best[0]
    print(f"Best candidate: {top.candidate_name} metrics={top.metric_values}")


if __name__ == "__main__":
    main()
