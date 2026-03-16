from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast


ROOT_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT_DIR / "runs"
DEFAULT_RUN_GLOB = "cifar100_*"
DEFAULT_JSON_OUTPUT = RUNS_DIR / "cifar100_full_eval_report.json"
DEFAULT_CSV_OUTPUT = RUNS_DIR / "cifar100_full_eval_report.csv"


@dataclass
class FrontierCandidate:
    run_name: str
    trial_id: str
    candidate_name: str
    candidate_file: Path
    generation: int
    frontier_accuracy: float | None
    frontier_cpu_inference_ms: float | None
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full CIFAR-100 eval on all candidates in run Pareto frontiers"
    )
    parser.add_argument(
        "--runs-glob",
        default=DEFAULT_RUN_GLOB,
        help="Glob inside runs/ to select run directories (default: cifar100_*)",
    )
    parser.add_argument(
        "--output-json",
        default=str(DEFAULT_JSON_OUTPUT),
        help="Path to write JSON report",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_CSV_OUTPUT),
        help="Path to write CSV report",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of concurrent full eval workers (default: 1)",
    )
    return parser.parse_args()


def load_evaluate_fn() -> Callable[[Path], dict[str, float]]:
    module_path = ROOT_DIR / "examples" / "cifar100" / "calibrate.py"
    spec = importlib.util.spec_from_file_location("cifar100_calibrate", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import evaluator from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluate_fn = getattr(module, "evaluate_fn", None)
    if evaluate_fn is None or not callable(evaluate_fn):
        raise RuntimeError(
            "examples/cifar100/calibrate.py is missing callable evaluate_fn"
        )
    return cast(Callable[[Path], dict[str, float]], evaluate_fn)


def collect_frontier_candidates(
    runs_glob: str,
) -> tuple[list[FrontierCandidate], list[str]]:
    candidates: list[FrontierCandidate] = []
    warnings: list[str] = []
    run_dirs = sorted([p for p in RUNS_DIR.glob(runs_glob) if p.is_dir()])

    for run_dir in run_dirs:
        seed_path = run_dir / "trials" / "seed.json"
        if seed_path.exists():
            try:
                seed_row = json.loads(seed_path.read_text(encoding="utf-8"))
                if isinstance(seed_row, dict):
                    seed_candidate_path = Path(str(seed_row.get("candidate_file", "")))
                    if seed_candidate_path.exists():
                        seed_metrics = seed_row.get("metric_values", {}) or {}
                        candidates.append(
                            FrontierCandidate(
                                run_name=run_dir.name,
                                trial_id=str(seed_row.get("trial_id", "seed")),
                                candidate_name=str(
                                    seed_row.get("candidate_name", "seed")
                                ),
                                candidate_file=seed_candidate_path,
                                generation=int(seed_row.get("generation", -1)),
                                frontier_accuracy=_float_or_none(
                                    seed_metrics.get("accuracy")
                                ),
                                frontier_cpu_inference_ms=_float_or_none(
                                    seed_metrics.get("cpu_inference_ms")
                                ),
                                source="seed",
                            )
                        )
                    else:
                        warnings.append(
                            f"Missing seed candidate file for {run_dir.name} -> {seed_candidate_path}"
                        )
                else:
                    warnings.append(
                        f"Skipping seed for {run_dir.name}: malformed seed.json"
                    )
            except Exception as exc:
                warnings.append(f"Skipping seed for {run_dir.name}: {exc}")
        else:
            warnings.append(
                f"Skipping seed for {run_dir.name}: missing trials/seed.json"
            )

        frontier_path = run_dir / "pareto_frontier.json"
        if not frontier_path.exists():
            warnings.append(f"Skipping {run_dir.name}: missing pareto_frontier.json")
            continue

        payload = json.loads(frontier_path.read_text(encoding="utf-8"))
        rows = payload.get("candidates", [])
        if not isinstance(rows, list):
            warnings.append(f"Skipping {run_dir.name}: malformed candidates list")
            continue

        for row in rows:
            if not isinstance(row, dict):
                warnings.append(
                    f"Skipping malformed row in {run_dir.name}/pareto_frontier.json"
                )
                continue
            candidate_path = Path(str(row.get("candidate_file", "")))
            if not candidate_path.exists():
                warnings.append(
                    f"Missing candidate file for {run_dir.name}:{row.get('candidate_name', '?')} -> {candidate_path}"
                )
                continue
            metrics = row.get("metric_values", {}) or {}
            candidates.append(
                FrontierCandidate(
                    run_name=run_dir.name,
                    trial_id=str(row.get("trial_id", "")),
                    candidate_name=str(row.get("candidate_name", "")),
                    candidate_file=candidate_path,
                    generation=int(row.get("generation", -1)),
                    frontier_accuracy=_float_or_none(metrics.get("accuracy")),
                    frontier_cpu_inference_ms=_float_or_none(
                        metrics.get("cpu_inference_ms")
                    ),
                    source="frontier",
                )
            )

    return candidates, warnings


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def evaluate_candidate(
    evaluate_fn: Callable[[Path], dict[str, float]],
    candidate: FrontierCandidate,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_name": candidate.run_name,
        "trial_id": candidate.trial_id,
        "candidate_name": candidate.candidate_name,
        "candidate_file": str(candidate.candidate_file),
        "generation": candidate.generation,
        "source": candidate.source,
        "frontier_accuracy": candidate.frontier_accuracy,
        "frontier_cpu_inference_ms": candidate.frontier_cpu_inference_ms,
    }
    try:
        full_metrics = evaluate_fn(candidate.candidate_file)
        full_accuracy = _float_or_none(full_metrics.get("accuracy"))
        full_cpu_ms = _float_or_none(full_metrics.get("cpu_inference_ms"))
        row.update(
            {
                "status": "success",
                "full_accuracy": full_accuracy,
                "full_cpu_inference_ms": full_cpu_ms,
                "accuracy_delta": (
                    None
                    if full_accuracy is None or candidate.frontier_accuracy is None
                    else full_accuracy - candidate.frontier_accuracy
                ),
                "cpu_inference_ms_delta": (
                    None
                    if full_cpu_ms is None
                    or candidate.frontier_cpu_inference_ms is None
                    else full_cpu_ms - candidate.frontier_cpu_inference_ms
                ),
                "error": None,
            }
        )
    except Exception as exc:
        row.update(
            {
                "status": "failed",
                "full_accuracy": None,
                "full_cpu_inference_ms": None,
                "accuracy_delta": None,
                "cpu_inference_ms_delta": None,
                "error": str(exc),
            }
        )
    return row


def write_json(path: Path, rows: list[dict[str, Any]], warnings: list[str]) -> None:
    payload = {
        "report": "cifar100_full_eval_frontiers",
        "count": len(rows),
        "warnings": warnings,
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "run_name",
        "trial_id",
        "candidate_name",
        "candidate_file",
        "generation",
        "source",
        "status",
        "frontier_accuracy",
        "frontier_cpu_inference_ms",
        "full_accuracy",
        "full_cpu_inference_ms",
        "accuracy_delta",
        "cpu_inference_ms_delta",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def _dominates_full(a: dict[str, Any], b: dict[str, Any]) -> bool:
    a_acc = _float_or_none(a.get("full_accuracy"))
    b_acc = _float_or_none(b.get("full_accuracy"))
    a_ms = _float_or_none(a.get("full_cpu_inference_ms"))
    b_ms = _float_or_none(b.get("full_cpu_inference_ms"))
    if a_acc is None or b_acc is None or a_ms is None or b_ms is None:
        return False
    all_no_worse = True
    any_strictly_better = False

    if a_acc < b_acc:
        all_no_worse = False
    elif a_acc > b_acc:
        any_strictly_better = True

    if a_ms > b_ms:
        all_no_worse = False
    elif a_ms < b_ms:
        any_strictly_better = True

    return all_no_worse and any_strictly_better


def filter_full_eval_pareto(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        run_name = str(row.get("run_name", ""))
        by_run.setdefault(run_name, []).append(row)

    filtered: list[dict[str, Any]] = []
    for run_rows in by_run.values():
        successes = [
            r
            for r in run_rows
            if r.get("status") == "success"
            and _float_or_none(r.get("full_accuracy")) is not None
            and _float_or_none(r.get("full_cpu_inference_ms")) is not None
        ]
        frontier: list[dict[str, Any]] = []
        for candidate in successes:
            is_pareto = True
            to_remove: list[int] = []
            for i in range(len(frontier)):
                if _dominates_full(frontier[i], candidate):
                    is_pareto = False
                    break
                if _dominates_full(candidate, frontier[i]):
                    to_remove.append(i)
            if is_pareto:
                frontier = [
                    frontier[i] for i in range(len(frontier)) if i not in to_remove
                ]
                frontier.append(candidate)
        filtered.extend(frontier)

    return filtered


def main() -> None:
    args = parse_args()
    evaluate_fn = load_evaluate_fn()
    candidates, warnings = collect_frontier_candidates(args.runs_glob)

    if not candidates:
        print(f"No candidates found under runs/{args.runs_glob}")
        for warning in warnings:
            print(f"warning: {warning}")
        return

    print(f"Found {len(candidates)} frontier candidates across runs/{args.runs_glob}")

    workers = max(1, args.max_workers)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(evaluate_candidate, evaluate_fn, candidate): candidate
            for candidate in candidates
        }
        for future in as_completed(future_map):
            candidate = future_map[future]
            row = future.result()
            rows.append(row)
            status = row["status"]
            if status == "success":
                print(
                    f"[{status}] {candidate.run_name}/{candidate.candidate_name} "
                    f"acc={row['full_accuracy']} cpu_ms={row['full_cpu_inference_ms']}"
                )
            else:
                print(
                    f"[{status}] {candidate.run_name}/{candidate.candidate_name} error={row['error']}"
                )

    rows.sort(
        key=lambda r: (str(r.get("run_name", "")), str(r.get("candidate_name", "")))
    )

    pareto_rows = filter_full_eval_pareto(rows)

    output_json = Path(args.output_json)
    output_csv = Path(args.output_csv)
    write_json(output_json, pareto_rows, warnings)
    write_csv(output_csv, pareto_rows)

    ok = len(pareto_rows)
    failed = len(rows) - sum(1 for r in rows if r.get("status") == "success")
    print(f"\nDone. pareto_success={ok} failed={failed}")
    print(f"JSON report: {output_json}")
    print(f"CSV report:  {output_csv}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
