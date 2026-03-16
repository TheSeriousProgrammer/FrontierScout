from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from frontierscout.models import TrialRecord
from frontierscout.utils import utc_now_iso, validate_study_name


class FileStorage:
    def __init__(self, root_dir: Path, study_name: str) -> None:
        validate_study_name(study_name)
        self.root_dir = root_dir
        self.study_name = study_name
        self.run_dir = self.root_dir / "runs" / study_name
        self.candidates_dir = self.run_dir / "candidates"
        self.trials_dir = self.run_dir / "trials"
        self.meta_dir = self.run_dir / "meta"
        self.llm_io_dir = self.run_dir / "llm_io"
        self.pareto_frontier_path = self.run_dir / "pareto_frontier.json"
        self.rolling_lessons_path = self.meta_dir / "rolling_lessons.md"
        self.counter_path = self.meta_dir / "candidate_counter.json"

        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.trials_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.llm_io_dir.mkdir(parents=True, exist_ok=True)

        if not self.rolling_lessons_path.exists():
            self.rolling_lessons_path.write_text("", encoding="utf-8")
        if not self.counter_path.exists():
            self.counter_path.write_text('{"next_id": 1}\n', encoding="utf-8")

    def next_candidate_name(self) -> str:
        data = json.loads(self.counter_path.read_text(encoding="utf-8"))
        next_id = int(data["next_id"])
        data["next_id"] = next_id + 1
        self.counter_path.write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        return f"train_{next_id:06d}"

    def candidate_path(self, candidate_name: str) -> Path:
        return self.candidates_dir / f"{candidate_name}.py"

    def retry_candidate_path(self, candidate_name: str, retry_index: int) -> Path:
        return self.candidates_dir / f"{candidate_name}.retry{retry_index:02d}.py"

    def save_candidate_code(
        self, candidate_name: str, code: str, retry_index: int | None = None
    ) -> Path:
        if retry_index is None:
            path = self.candidate_path(candidate_name)
        else:
            path = self.retry_candidate_path(candidate_name, retry_index)
        path.write_text(code, encoding="utf-8")
        return path

    def save_trial(self, trial: TrialRecord) -> Path:
        path = self.trials_dir / f"{trial.trial_id}.json"
        path.write_text(trial.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    def load_trials(self) -> list[TrialRecord]:
        trials: list[TrialRecord] = []
        for p in sorted(self.trials_dir.glob("*.json")):
            trials.append(
                TrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
            )
        return trials

    def get_memory_bundle(self) -> str:
        rolling = self.rolling_lessons_path.read_text(encoding="utf-8").strip()
        output: list[str] = [
            "# Rolling lessons",
            rolling or "(none)",
        ]
        return "\n\n".join(output)

    def update_rolling_lessons(self, summary: str, generation: int) -> None:
        current = self.rolling_lessons_path.read_text(encoding="utf-8").strip()
        lines = current.splitlines() if current else []
        lines.append(f"[{utc_now_iso()}] Generation:{generation}")
        lines.extend(summary.splitlines())
        self.rolling_lessons_path.write_text(
            "\n".join(lines).strip() + "\n", encoding="utf-8"
        )

    def save_researcher_messages_markdown(
        self,
        generation: int,
        messages: list[dict[str, Any]],
    ) -> Path:
        path = self.llm_io_dir / f"researcher_{generation}.md"
        lines: list[str] = [
            f"# researcher generation {generation}",
            "",
        ]

        for idx, message in enumerate(messages, start=1):
            role = str(message.get("role", "unknown"))
            content = str(message.get("content", "") or "")
            lines.append(f"## {idx}. {role}")
            lines.append("")
            lines.append("```text")
            lines.append(content)
            lines.append("```")

            tool_calls = message.get("tool_calls")
            if tool_calls:
                lines.append("")
                lines.append("### tool_calls")
                lines.append("```json")
                lines.append(json.dumps(tool_calls, indent=2, ensure_ascii=True))
                lines.append("```")

            tool_name = message.get("name")
            if tool_name:
                lines.append("")
                lines.append(f"- tool_name: `{tool_name}`")

            lines.append("")

        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def save_pareto_frontier(self, trials: list[TrialRecord]) -> Path:
        payload = {
            "updated_at": utc_now_iso(),
            "count": len(trials),
            "candidates": [
                {
                    "trial_id": t.trial_id,
                    "candidate_name": t.candidate_name,
                    "candidate_file": t.candidate_file,
                    "generation": t.generation,
                    "score": t.score,
                    "metric_values": t.metric_values,
                    "status": t.status.value,
                }
                for t in trials
            ],
        }
        self.pareto_frontier_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        return self.pareto_frontier_path
