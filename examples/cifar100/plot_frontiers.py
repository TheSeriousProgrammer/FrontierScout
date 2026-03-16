from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go


ROOT_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT_DIR / "runs"
DEFAULT_REPORT = RUNS_DIR / "cifar100_full_eval_report.csv"
DEFAULT_TORCHVISION = RUNS_DIR / "cifar100_torchvision_full_eval.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot CIFAR-100 frontiers + seed + torchvision baselines"
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT),
        help="Path to cifar100_full_eval_report.csv",
    )
    parser.add_argument(
        "--torchvision",
        default=str(DEFAULT_TORCHVISION),
        help="Path to cifar100_torchvision_full_eval.csv",
    )
    parser.add_argument(
        "--output-html",
        default=str(RUNS_DIR / "cifar100_frontiers_plot.html"),
        help="Output HTML file for the plot",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    lines = text.splitlines()
    headers = lines[0].split(",")
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        cols = line.split(",")
        if len(cols) != len(headers):
            continue
        rows.append(dict(zip(headers, cols)))
    return rows


def float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def main() -> None:
    args = parse_args()
    report_path = Path(args.report)
    tv_path = Path(args.torchvision)

    report_rows = read_csv(report_path)
    tv_rows = read_csv(tv_path) if tv_path.exists() else []

    if not report_rows:
        raise SystemExit(f"No rows found in {report_path}")

    by_run: dict[str, list[dict[str, str]]] = {}
    for row in report_rows:
        run_name = row.get("run_name", "unknown")
        by_run.setdefault(run_name, []).append(row)

    fig = go.Figure()

    seed_rows: list[dict[str, str]] = []
    for run_name, rows in sorted(by_run.items()):
        frontier = [r for r in rows if r.get("source") == "frontier"]
        seed = [r for r in rows if r.get("source") == "seed"]
        if seed:
            seed_rows.append(seed[0])

        fx = [float_or_none(r.get("full_cpu_inference_ms")) for r in frontier]
        fy = [float_or_none(r.get("full_accuracy")) for r in frontier]
        ftext = [r.get("candidate_name", "") for r in frontier]
        paired = [(x, y) for x, y in zip(fx, fy) if x is not None and y is not None]
        if paired:
            paired.sort(key=lambda p: p[0])
            line_x = [p[0] for p in paired]
            line_y = [p[1] for p in paired]
            fig.add_trace(
                go.Scatter(
                    x=line_x,
                    y=line_y,
                    mode="lines+markers",
                    name=f"{run_name} frontier",
                    text=ftext,
                    marker=dict(size=8, symbol="circle"),
                    line=dict(width=1.5),
                )
            )

    if seed_rows:
        seed_xs = [float_or_none(row.get("full_cpu_inference_ms")) for row in seed_rows]
        seed_ys = [float_or_none(row.get("full_accuracy")) for row in seed_rows]
        seed_pairs = [
            (x, y) for x, y in zip(seed_xs, seed_ys) if x is not None and y is not None
        ]
        if seed_pairs:
            avg_x = sum(p[0] for p in seed_pairs) / len(seed_pairs)
            avg_y = sum(p[1] for p in seed_pairs) / len(seed_pairs)
        else:
            avg_x = None
            avg_y = None
        sx = [avg_x]
        sy = [avg_y]
        fig.add_trace(
            go.Scatter(
                x=sx,
                y=sy,
                mode="markers",
                name="seed (avg)",
                marker=dict(size=14, symbol="star"),
            )
        )

    if tv_rows:
        for row in tv_rows:
            tx = float_or_none(row.get("cpu_inference_ms"))
            ty = float_or_none(row.get("accuracy"))
            model_name = row.get("model", "torchvision")
            fig.add_trace(
                go.Scatter(
                    x=[tx],
                    y=[ty],
                    mode="markers",
                    name=f"torchvision {model_name}",
                    text=[model_name],
                    marker=dict(size=10, symbol="square"),
                )
            )

    fig.update_layout(
        title="CIFAR-100 (Single Epoch) Full Eval Frontiers vs Seed vs Torchvision",
        xaxis_title="CPU inference ms (lower is better)",
        yaxis_title="Accuracy (higher is better)",
        template="plotly_white",
        legend=dict(orientation="v"),
    )

    output_html = Path(args.output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_html), include_plotlyjs="cdn")
    print(f"Wrote plot to {output_html}")


if __name__ == "__main__":
    main()
