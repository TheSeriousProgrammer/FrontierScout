from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


@dataclass
class ModelSpec:
    name: str
    builder: Callable[[], nn.Module]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full CIFAR-100 eval for torchvision baselines (32x32 input)"
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["resnet18", "resnet50", "shufflenet_v2_x1_0", "squeezenet1_1"],
        help="Subset of models to run",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--full-eval", action="store_true", help="Run full eval")
    parser.add_argument(
        "--quick-size-mult",
        type=int,
        default=5,
        help="Subset size multiplier for quick eval (batch-size * mult)",
    )
    parser.add_argument(
        "--output-csv",
        default=str(Path("runs") / "cifar100_torchvision_full_eval.csv"),
        help="Path to write CSV report",
    )
    return parser.parse_args()


def sample_subset(dataset, size: int, seed: int) -> Subset:
    count = min(size, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def build_resnet18() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model


def build_resnet50() -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model


def build_shufflenet_v2_x1_0() -> nn.Module:
    model = models.shufflenet_v2_x1_0(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model


def build_squeezenet1_1() -> nn.Module:
    model = models.squeezenet1_1(weights=None)
    model.classifier[1] = nn.Conv2d(512, 100, kernel_size=1)
    model.num_classes = 100
    return model


def build_specs() -> dict[str, ModelSpec]:
    return {
        "resnet18": ModelSpec("resnet18", build_resnet18),
        "resnet50": ModelSpec("resnet50", build_resnet50),
        "shufflenet_v2_x1_0": ModelSpec("shufflenet_v2_x1_0", build_shufflenet_v2_x1_0),
        "squeezenet1_1": ModelSpec("squeezenet1_1", build_squeezenet1_1),
    }


def evaluate(
    build_model: Callable[[], nn.Module],
    full_eval: bool,
    batch_size: int,
    quick_size_mult: int,
) -> dict[str, float]:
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

    if not full_eval:
        quick_size = batch_size * quick_size_mult
        train_set = sample_subset(train_set, quick_size, seed=44)
        test_set = sample_subset(test_set, quick_size, seed=45)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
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


def main() -> None:
    args = parse_args()
    specs = build_specs()
    selected = [name for name in args.models if name in specs]
    unknown = [name for name in args.models if name not in specs]
    if unknown:
        print(f"Unknown models: {', '.join(unknown)}")
    if not selected:
        print("No valid models selected")
        return

    rows: list[dict[str, float | str]] = []
    for name in selected:
        spec = specs[name]
        print(f"\n=== {name} ===")
        metrics = evaluate(
            build_model=spec.builder,
            full_eval=True,
            batch_size=args.batch_size,
            quick_size_mult=args.quick_size_mult,
        )
        print(
            f"accuracy={metrics['accuracy']} cpu_inference_ms={metrics['cpu_inference_ms']}"
        )
        rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "cpu_inference_ms": metrics["cpu_inference_ms"],
            }
        )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "accuracy", "cpu_inference_ms"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"\nCSV report: {output_csv}")


if __name__ == "__main__":
    main()
