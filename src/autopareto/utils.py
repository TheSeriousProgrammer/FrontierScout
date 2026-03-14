from __future__ import annotations

import math
import random
import re
from datetime import datetime, timezone
from typing import Sequence, TypeVar


STUDY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


T = TypeVar("T")


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).replace(microsecond=0).isoformat()


def validate_study_name(name: str) -> None:
    if not STUDY_NAME_RE.fullmatch(name):
        raise ValueError(
            "Invalid study_name. Use 1-64 chars [A-Za-z0-9._-] and start with alnum."
        )


def _softmax(values: list[float], temperature: float) -> list[float]:
    if not values:
        return []
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    shifted = [v / temperature for v in values]
    m = max(shifted)
    exps = [math.exp(v - m) for v in shifted]
    z = sum(exps)
    return [v / z for v in exps]


def weighted_sample_without_replacement(
    items: Sequence[T],
    scores: list[float],
    k: int,
    temperature: float,
) -> list[T]:
    if len(items) != len(scores):
        raise ValueError("items and scores length mismatch")
    if k <= 0 or not items:
        return []

    chosen: list[T] = []
    remaining_items = list(items)
    remaining_scores = list(scores)
    sample_count = min(k, len(remaining_items))

    for _ in range(sample_count):
        probs = _softmax(remaining_scores, temperature)
        idx = random.choices(range(len(remaining_items)), weights=probs, k=1)[0]
        chosen.append(remaining_items.pop(idx))
        remaining_scores.pop(idx)
    return chosen


def summarize_error(stderr: str, stdout: str, max_chars: int = 600) -> str:
    raw = (
        (stderr or "").strip() or (stdout or "").strip() or "Unknown evaluator failure"
    )
    compact = " ".join(raw.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def split_experiments_sections(markdown_text: str) -> list[str]:
    text = markdown_text.strip()
    if not text:
        return []
    sections: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("## ") and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return sections
