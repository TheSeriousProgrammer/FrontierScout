from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


RUN_PREFIX = "cifar100_calibrate_"
X_METRIC = "cpu_inference_ms"
Y_METRIC = "accuracy"


@dataclass
class Point:
    x: float
    y: float


def format_model_name(run_dir_name: str) -> str:
    suffix = run_dir_name[len(RUN_PREFIX) :]
    return suffix.replace("_", "/")


def load_frontiers(runs_dir: Path) -> dict[str, list[Point]]:
    frontiers: dict[str, list[Point]] = {}
    for run_dir in sorted(runs_dir.glob(f"{RUN_PREFIX}*")):
        frontier_path = run_dir / "pareto_frontier.json"
        if not frontier_path.exists():
            continue

        data = json.loads(frontier_path.read_text())
        points: list[Point] = []
        for candidate in data.get("candidates", []):
            metric_values = candidate.get("metric_values", {})
            if X_METRIC not in metric_values or Y_METRIC not in metric_values:
                continue
            points.append(
                Point(float(metric_values[X_METRIC]), float(metric_values[Y_METRIC]))
            )

        if points:
            points.sort(key=lambda p: p.x)
            frontiers[format_model_name(run_dir.name)] = points

    return frontiers


def load_shared_seed(runs_dir: Path) -> Point | None:
    for run_dir in sorted(runs_dir.glob(f"{RUN_PREFIX}*")):
        seed_path = run_dir / "trials" / "seed.json"
        if not seed_path.exists():
            continue
        data = json.loads(seed_path.read_text())
        metric_values = data.get("metric_values", {})
        if X_METRIC in metric_values and Y_METRIC in metric_values:
            return Point(float(metric_values[X_METRIC]), float(metric_values[Y_METRIC]))
    return None


def to_svg(
    frontiers: dict[str, list[Point]], seed: Point | None, output_path: Path
) -> None:
    if not frontiers:
        raise RuntimeError("No CIFAR100 pareto frontiers found under runs directory")

    all_points = [p for points in frontiers.values() for p in points]
    if seed is not None:
        all_points.append(seed)

    min_x = min(p.x for p in all_points)
    max_x = max(p.x for p in all_points)
    min_y = min(p.y for p in all_points)
    max_y = max(p.y for p in all_points)

    x_pad = max((max_x - min_x) * 0.08, 1e-6)
    y_pad = max((max_y - min_y) * 0.08, 1e-6)

    min_x = max(0.0, min_x - x_pad)
    max_x += x_pad
    min_y = max(0.0, min_y - y_pad)
    max_y = min(1.0, max_y + y_pad)

    width = 1280
    height = 860
    left = 90
    right = 320
    top = 40
    bottom = 90
    plot_w = width - left - right
    plot_h = height - top - bottom

    def sx(x: float) -> float:
        return left + (x - min_x) * plot_w / (max_x - min_x)

    def sy(y: float) -> float:
        return top + plot_h - (y - min_y) * plot_h / (max_y - min_y)

    palette = [
        "#0f766e",
        "#b45309",
        "#0369a1",
        "#a21caf",
        "#be123c",
        "#15803d",
        "#7c3aed",
        "#334155",
        "#c2410c",
        "#1d4ed8",
    ]

    lines: list[str] = []
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    )
    lines.append('<rect width="100%" height="100%" fill="#fcfcfb"/>')
    lines.append(
        '<text x="90" y="28" font-family="monospace" font-size="20" fill="#0f172a">CIFAR100 Pareto Frontiers by Model</text>'
    )
    lines.append(
        '<text x="90" y="50" font-family="monospace" font-size="12" fill="#334155">x = cpu_inference_ms (lower is better), y = accuracy (higher is better)</text>'
    )

    for i in range(6):
        xv = min_x + (max_x - min_x) * i / 5
        xpix = sx(xv)
        lines.append(
            f'<line x1="{xpix:.2f}" y1="{top}" x2="{xpix:.2f}" y2="{top + plot_h}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xpix:.2f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="monospace" font-size="11" fill="#475569">{xv:.4f}</text>'
        )

    for i in range(6):
        yv = min_y + (max_y - min_y) * i / 5
        ypix = sy(yv)
        lines.append(
            f'<line x1="{left}" y1="{ypix:.2f}" x2="{left + plot_w}" y2="{ypix:.2f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 10}" y="{ypix + 4:.2f}" text-anchor="end" font-family="monospace" font-size="11" fill="#475569">{yv:.4f}</text>'
        )

    lines.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#0f172a" stroke-width="1.2"/>'
    )

    legend_y = 95
    for idx, (model, points) in enumerate(frontiers.items()):
        color = palette[idx % len(palette)]
        path = " ".join(f"{sx(p.x):.2f},{sy(p.y):.2f}" for p in points)
        lines.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.2"/>'
        )
        for point in points:
            lines.append(
                f'<circle cx="{sx(point.x):.2f}" cy="{sy(point.y):.2f}" r="3.8" fill="{color}"/>'
            )

        ly = legend_y + idx * 24
        lines.append(
            f'<line x1="{width - right + 20}" y1="{ly}" x2="{width - right + 50}" y2="{ly}" stroke="{color}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{width - right + 58}" y="{ly + 4}" font-family="monospace" font-size="12" fill="#0f172a">{model}</text>'
        )

    if seed is not None:
        x0 = sx(seed.x)
        y0 = sy(seed.y)
        lines.append(
            f'<line x1="{x0 - 6:.2f}" y1="{y0 - 6:.2f}" x2="{x0 + 6:.2f}" y2="{y0 + 6:.2f}" stroke="#111827" stroke-width="2"/>'
        )
        lines.append(
            f'<line x1="{x0 - 6:.2f}" y1="{y0 + 6:.2f}" x2="{x0 + 6:.2f}" y2="{y0 - 6:.2f}" stroke="#111827" stroke-width="2"/>'
        )
        lines.append(
            f'<circle cx="{x0:.2f}" cy="{y0:.2f}" r="8" fill="none" stroke="#111827" stroke-width="1.5"/>'
        )
        ly = legend_y + len(frontiers) * 24
        lines.append(
            f'<circle cx="{width - right + 35}" cy="{ly}" r="6" fill="none" stroke="#111827" stroke-width="1.5"/>'
        )
        lines.append(
            f'<line x1="{width - right + 30}" y1="{ly - 5}" x2="{width - right + 40}" y2="{ly + 5}" stroke="#111827" stroke-width="1.7"/>'
        )
        lines.append(
            f'<line x1="{width - right + 30}" y1="{ly + 5}" x2="{width - right + 40}" y2="{ly - 5}" stroke="#111827" stroke-width="1.7"/>'
        )
        lines.append(
            f'<text x="{width - right + 58}" y="{ly + 4}" font-family="monospace" font-size="12" fill="#0f172a">seed (single shared reference)</text>'
        )

    lines.append("</svg>")
    output_path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot CIFAR100 pareto frontiers")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/cifar100_pareto_frontiers.svg"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frontiers = load_frontiers(args.runs_dir)
    seed = load_shared_seed(args.runs_dir)
    to_svg(frontiers, seed, args.out)
    print(f"Wrote {args.out}")
    print(f"Models plotted: {len(frontiers)}")


if __name__ == "__main__":
    main()
