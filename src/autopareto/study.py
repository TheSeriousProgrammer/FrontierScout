from __future__ import annotations

import json
import re
from pathlib import Path

from autopareto.llm import ResearcherAgent
from autopareto.models import MetricDirection, StudySettings, TrialRecord, TrialStatus
from autopareto.prompting import PromptRenderer
from autopareto.storage import FileStorage
from autopareto.utils import (
    summarize_error,
    utc_now_iso,
    weighted_sample_without_replacement,
)


class AutoParetoStudy:
    def __init__(self, settings: StudySettings, root_dir: Path | None = None) -> None:
        self.settings = settings
        self.root_dir = root_dir or Path.cwd()

        self.storage = FileStorage(self.root_dir, settings.study_name)
        api_key = settings.resolved_llm_api_key()
        api_base = settings.resolved_llm_base_url()
        self.researcher = ResearcherAgent(
            settings.research_model,
            api_base=api_base,
            api_key=api_key,
        )
        self.prompt_renderer = PromptRenderer()
        self.evaluate_fn = settings.evaluate_fn
        self._global_pareto_frontier: list[TrialRecord] = []

    def _v(self, message: str) -> None:
        if self.settings.verbose:
            print(f"[verbose] {message}")

    def optimize(self) -> list[TrialRecord]:
        history = self.storage.load_trials()
        self._v(f"Loaded {len(history)} existing trials")
        self._ensure_seed_trial(history)
        self._initialize_pareto_state(history)
        for generation in range(self.settings.generations):
            self._v(f"Generation {generation} started")
            parent_trials = self._select_parents(history, generation)
            if parent_trials:
                self._v(
                    "Selected parents: "
                    + ", ".join(self._format_trial_brief(p) for p in parent_trials)
                )
            else:
                self._v("Selected parents: none")
            batch = self._run_generation(generation, parent_trials)
            history.extend(batch)
            best = self.best_trials()
            if best:
                if self.settings.is_multi_metric:
                    self._v(
                        f"Generation {generation} finished; current Pareto frontier size={len(best)}"
                    )
                else:
                    self._v(
                        f"Generation {generation} finished; best so far {best[0].candidate_name} score={best[0].score}"
                    )
            else:
                self._v(f"Generation {generation} finished; no successful trials yet")
            self._print_updated_pareto_frontier(generation, best)

        final_frontier = self.best_trials(history)
        self.storage.save_pareto_frontier(final_frontier)
        self._v(f"Saved pareto_frontier.json with {len(final_frontier)} candidate(s)")
        return history

    def best_trials(
        self, history: list[TrialRecord] | None = None
    ) -> list[TrialRecord]:
        trials = history if history is not None else self.storage.load_trials()
        successes = [t for t in trials if t.status == TrialStatus.SUCCESS]
        if not successes:
            return []
        if self.settings.is_multi_metric:
            if not self._global_pareto_frontier:
                self._initialize_pareto_state(trials)
            return list(self._global_pareto_frontier)

        metric_name = self.settings.primary_metric.metric_name
        direction = self.settings.primary_metric.metric_direction
        with_values = [
            t for t in successes if self._trial_metric_value(t, metric_name) is not None
        ]
        if not with_values:
            return []
        reverse = direction == MetricDirection.maximize
        best = sorted(
            with_values,
            key=lambda t: float(self._trial_metric_value(t, metric_name) or 0.0),
            reverse=reverse,
        )[0]
        return [best]

    def _ensure_seed_trial(self, history: list[TrialRecord]) -> None:
        if any(t.trial_id == "seed" for t in history):
            self._v("Seed trial already present")
            return

        self._v("Evaluating seed candidate")
        seed_code = Path(self.settings.seed_file).read_text(encoding="utf-8")
        seed_path = self.storage.save_candidate_code("seed", seed_code)
        seed_trial = TrialRecord(
            trial_id="seed",
            generation=-1,
            candidate_name="seed",
            candidate_file=str(seed_path),
            parent_names=[],
            status=TrialStatus.PENDING,
            created_at=utc_now_iso(),
        )

        ##Seed Trial should always work!!! Else let the user debug the issues
        seed_trial.metric_values = self._evaluate_candidate_metrics(seed_path)
        seed_trial.score = self._primary_metric_value(seed_trial.metric_values)
        seed_trial.status = TrialStatus.SUCCESS
        self._v(f"Seed success {self._format_metrics(seed_trial.metric_values)}")

        seed_trial.completed_at = utc_now_iso()
        self.storage.save_trial(seed_trial)
        history.append(seed_trial)

    def _run_generation(
        self, generation: int, parents: list[TrialRecord]
    ) -> list[TrialRecord]:
        target_names = [
            self.storage.next_candidate_name()
            for _ in range(self.settings.candidates_per_generation)
        ]
        parent_snippets = self._render_parents(parents)
        memory = self.storage.get_memory_bundle(
            self.settings.experiments_recent_entries
        )

        prompt = self.prompt_renderer.render(
            "research_prompt.j2",
            generation=generation,
            target_files_csv=", ".join(f"{name}.py" for name in target_names),
            parent_snippets=parent_snippets,
            memory=memory,
            metrics=self.settings.metrics,
        )

        self._v(f"Calling research LLM for generation {generation}")

        messages = [{"role": "user", "content": prompt}]
        candidate_codes: list[str] | None = None
        max_parse_attempts = 3
        for attempt in range(1, max_parse_attempts + 1):
            messages = self.researcher.generate_with_tools(messages)
            suggestions_text = str(messages[-1].get("content", "") or "")
            self._v(
                f"Research response received ({len(suggestions_text)} chars) on attempt {attempt}/{max_parse_attempts}"
            )
            try:
                candidate_codes = self._parse_candidate_payload(
                    suggestions_text, target_names
                )
                break
            except ValueError as exc:
                if attempt >= max_parse_attempts:
                    self.storage.save_researcher_messages_markdown(
                        generation=generation,
                        messages=messages,
                    )
                    raise ValueError(
                        "Could not parse candidate payload after "
                        f"{max_parse_attempts} attempts: {exc}"
                    ) from exc
                reminder = self._render_candidate_output_reminder(
                    target_names=target_names,
                    attempt=attempt,
                    max_attempts=max_parse_attempts,
                )
                self._v(
                    f"Candidate payload parse failed on attempt {attempt}; requesting strict reformat"
                )
                messages.append({"role": "user", "content": reminder})

        if candidate_codes is None:
            raise RuntimeError("Unexpected parse loop state: candidate_codes is None")

        self._v(f"Parsed {len(candidate_codes)} candidates")

        outcomes: list[TrialRecord] = []
        for idx, (name, code) in enumerate(zip(target_names, candidate_codes), start=1):
            self._v(f"Evaluating {name} ({idx}/{len(target_names)})")
            trial_id = f"g{generation:03d}_t{idx:03d}_{name}"
            trial = TrialRecord(
                trial_id=trial_id,
                generation=generation,
                candidate_name=name,
                candidate_file=str(self.storage.candidate_path(name)),
                parent_names=[p.candidate_name for p in parents],
                status=TrialStatus.PENDING,
                created_at=utc_now_iso(),
            )

            candidate_path = self.storage.save_candidate_code(name, code)
            trial.candidate_file = str(candidate_path)
            try:
                trial.metric_values = self._evaluate_candidate_metrics(candidate_path)
                trial.score = self._primary_metric_value(trial.metric_values)
                trial.status = TrialStatus.SUCCESS
                trial.completed_at = utc_now_iso()
                self.storage.save_trial(trial)
                outcomes.append(trial)
                self._v(f"{name} success {self._format_metrics(trial.metric_values)}")
                continue
            except Exception as exc:
                trial.status = TrialStatus.FAILED
                trial.error_summary = summarize_error(str(exc), "")

            fixed_trial = self._retry_fix_if_enabled(trial, code)
            if fixed_trial is not None:
                outcomes.append(fixed_trial)
                self._v(
                    f"{name} recovered after retry {self._format_metrics(fixed_trial.metric_values)}"
                )
            else:
                trial.completed_at = utc_now_iso()
                self.storage.save_trial(trial)
                outcomes.append(trial)
                self._v(f"{name} failed: {trial.error_summary}")

        outcomes_str = "\n".join([o.render(include_code=False) for o in outcomes])
        summarizer_prompt = self.prompt_renderer.render(
            "summarizer_prompt.j2",
            outcome_str=outcomes_str,
        )
        messages.append({"role": "user", "content": summarizer_prompt})
        messages = self.researcher.generate_with_tools(messages=messages)
        summary = messages[-1]["content"]

        self.storage.save_researcher_messages_markdown(
            generation=generation,
            messages=messages,
        )

        self.storage.update_rolling_lessons(summary, generation)

        self._update_pareto_frontier(outcomes)
        self._v(f"Generation {generation} summarizer completed")
        return outcomes

    def _retry_fix_if_enabled(
        self, trial: TrialRecord, failed_code: str
    ) -> TrialRecord | None:
        if self.settings.max_fix_retries <= 0:
            return None

        current = trial
        current_failed_code = failed_code
        for retry_idx in range(1, self.settings.max_fix_retries + 1):
            self._v(
                f"Retry {retry_idx}/{self.settings.max_fix_retries} for {current.candidate_name}"
            )
            prompt = self.prompt_renderer.render(
                "fix_prompt.j2",
                candidate_name=current.candidate_name,
                retry_idx=retry_idx,
                error_summary=current.error_summary or "Unknown error",
                failed_code=current_failed_code,
            )
            fixed_text = self.researcher.generate(prompt)
            fixed_code = self._extract_single_code_block_or_raw(fixed_text)

            retry_path = self.storage.save_candidate_code(
                current.candidate_name,
                fixed_code,
                retry_index=retry_idx,
            )
            current.retries = retry_idx

            try:
                current.metric_values = self._evaluate_candidate_metrics(retry_path)
                current.score = self._primary_metric_value(current.metric_values)
                current.status = TrialStatus.SUCCESS
                current.error_summary = None
                current.candidate_file = str(retry_path)
                current.completed_at = utc_now_iso()
                self.storage.save_trial(current)
                self._v(
                    f"Retry success for {current.candidate_name} {self._format_metrics(current.metric_values)}"
                )
                return current
            except Exception as exc:
                current.status = TrialStatus.FAILED
                current.error_summary = summarize_error(str(exc), "")
            current.candidate_file = str(retry_path)
            current_failed_code = fixed_code
            self._v(
                f"Retry failed for {current.candidate_name}: {current.error_summary}"
            )

        return None

    def _select_parents(
        self, history: list[TrialRecord], generation: int
    ) -> list[TrialRecord]:
        if self.settings.is_multi_metric:
            frontier = self._global_pareto_frontier
            if not frontier:
                return []
            if len(frontier) <= self.settings.parent_sample_size:
                return list(frontier)
            # Use existing weighted sampler for randomization in multi-metric mode, but on frontier only.
            scores = [
                1.0 for _ in frontier
            ]  # All the points in the frontier are considered equal in random sampling
            return weighted_sample_without_replacement(
                items=frontier,
                scores=scores,
                k=self.settings.parent_sample_size,
                temperature=max(self.settings.parent_temperature, 1e-6),
            )

        successes = [
            t
            for t in history
            if t.status == TrialStatus.SUCCESS and t.score is not None
        ]
        if not successes:
            return []

        reverse = (
            self.settings.primary_metric.metric_direction == MetricDirection.maximize
        )
        ranked = sorted(
            successes,
            key=lambda t: float(t.score if t.score is not None else 0.0),
            reverse=reverse,
        )
        pool = ranked[: self.settings.parent_pool_size]

        scores = [float(t.score if t.score is not None else 0.0) for t in pool]
        if self.settings.primary_metric.metric_direction == MetricDirection.minimize:
            scores = [-s for s in scores]

        sampled = weighted_sample_without_replacement(
            items=pool,
            scores=scores,
            k=self.settings.parent_sample_size,
            temperature=self.settings.parent_temperature,
        )
        return sampled

    def _render_parents(self, parents: list[TrialRecord]) -> str:
        if not parents:
            return "No parents yet. Start from seed ideas."
        lines: list[str] = []
        for p in parents:
            path = Path(p.candidate_file)
            code = (
                path.read_text(encoding="utf-8") if path.exists() else "<missing file>"
            )
            lines.append(
                f"Parent {p.candidate_name}, metrics={self._format_metrics(p.metric_values)}, status={p.status.value}"
            )
            lines.append("```python")
            lines.append(code)
            lines.append("```")
        return "\n".join(lines)

    def _normalize_metric_values(
        self, eval_result: float | dict[str, float]
    ) -> dict[str, float]:
        metric_names = [m.metric_name for m in self.settings.metrics]
        if isinstance(eval_result, dict):
            missing = [name for name in metric_names if name not in eval_result]
            if missing:
                raise ValueError(
                    f"evaluate_fn returned missing metrics: {', '.join(missing)}"
                )
            return {name: float(eval_result[name]) for name in metric_names}

        if self.settings.is_multi_metric:
            raise ValueError(
                "evaluate_fn must return dict[str, float] when using multiple metrics"
            )
        return {self.settings.primary_metric.metric_name: float(eval_result)}

    def _evaluate_candidate_metrics(self, candidate_path: Path) -> dict[str, float]:
        repeats = self.settings.repeat_eval
        totals: dict[str, float] | None = None
        for repeat_idx in range(1, repeats + 1):
            if repeats > 1:
                self._v(
                    f"Evaluation repeat {repeat_idx}/{repeats} for {candidate_path.name}"
                )
            current = self._normalize_metric_values(self.evaluate_fn(candidate_path))
            if totals is None:
                totals = {name: 0.0 for name in current}
            for name, value in current.items():
                totals[name] += float(value)

        if totals is None:
            raise RuntimeError("No evaluation results collected")
        averaged = {name: value / repeats for name, value in totals.items()}
        if repeats > 1:
            self._v(f"Averaged metrics for {candidate_path.name}: {averaged}")
        return averaged

    def _primary_metric_value(
        self, metric_values: dict[str, float] | None
    ) -> float | None:
        if metric_values is None:
            return None
        return metric_values.get(self.settings.primary_metric.metric_name)

    def _trial_metric_value(self, trial: TrialRecord, metric_name: str) -> float | None:
        if trial.metric_values is None:
            return None
        return trial.metric_values.get(metric_name)

    def _dominates(self, a: TrialRecord, b: TrialRecord) -> bool:
        if a.metric_values is None or b.metric_values is None:
            return False
        all_no_worse = True
        any_strictly_better = False
        for spec in self.settings.metrics:
            av = a.metric_values.get(spec.metric_name)
            bv = b.metric_values.get(spec.metric_name)
            if av is None or bv is None:
                return False
            if spec.metric_direction == MetricDirection.maximize:
                if av < bv:
                    all_no_worse = False
                    break
                if av > bv:
                    any_strictly_better = True
            else:
                if av > bv:
                    all_no_worse = False
                    break
                if av < bv:
                    any_strictly_better = True
        return all_no_worse and any_strictly_better

    def _initialize_pareto_state(self, history: list[TrialRecord]) -> None:
        self._global_pareto_frontier = []
        if not self.settings.is_multi_metric:
            return

        successful = [t for t in history if t.status == TrialStatus.SUCCESS]
        self._update_pareto_frontier(successful)

    def _update_pareto_frontier(self, trials: list[TrialRecord]) -> None:
        if not self.settings.is_multi_metric:
            return
        new_successes = [t for t in trials if t.status == TrialStatus.SUCCESS]
        if not new_successes:
            return

        for trial in new_successes:
            potential_pareto_point = True
            existing_indexes_to_be_kicked_out = []
            for i in range(len(self._global_pareto_frontier)):
                if self._dominates(self._global_pareto_frontier[i], trial):
                    potential_pareto_point = False
                    break
                elif self._dominates(trial, self._global_pareto_frontier[i]):
                    existing_indexes_to_be_kicked_out.append(i)

            if potential_pareto_point:
                self._global_pareto_frontier = [
                    self._global_pareto_frontier[i]
                    for i in range(len(self._global_pareto_frontier))
                    if i not in existing_indexes_to_be_kicked_out
                ]
                self._global_pareto_frontier.append(trial)

    def _format_metrics(self, metric_values: dict[str, float] | None) -> str:
        if not metric_values:
            return "{}"
        ordered = [
            f"{spec.metric_name}={metric_values.get(spec.metric_name)}"
            for spec in self.settings.metrics
        ]
        return "{" + ", ".join(ordered) + "}"

    def _format_trial_brief(self, trial: TrialRecord) -> str:
        return f"{trial.candidate_name}(metrics={self._format_metrics(trial.metric_values)})"

    def _print_updated_pareto_frontier(
        self, generation: int, frontier: list[TrialRecord]
    ) -> None:
        print(f"Updated Pareto frontier after generation {generation}:")
        if not frontier:
            print("- (none)")
            return
        for trial in frontier:
            print(
                f"- {trial.candidate_name}: {self._format_metrics(trial.metric_values)}"
            )

    def _render_frontier(self, frontier: list[TrialRecord]) -> str:
        if not frontier:
            return "(none)"
        return "\n".join(
            f"- {trial.candidate_name}: {self._format_metrics(trial.metric_values)}"
            for trial in frontier
        )

    def _parse_candidate_payload(self, raw: str, target_names: list[str]) -> list[str]:
        text = raw.strip()

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                codes = [
                    str(item.get("code", "")).strip()
                    for item in parsed
                    if isinstance(item, dict)
                ]
                if len(codes) >= len(target_names):
                    return codes[: len(target_names)]
        except Exception:
            pass

        codes_by_name = self._parse_named_file_blocks(text)
        if codes_by_name:
            out = []
            for name in target_names:
                key = f"{name}.py"
                if key not in codes_by_name:
                    raise ValueError(f"Missing file block for {key}")
                out.append(codes_by_name[key])
            return out

        fallback_blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
        cleaned = [b.strip() for b in fallback_blocks if b.strip()]
        if len(cleaned) >= len(target_names):
            return cleaned[: len(target_names)]

        raise ValueError("Could not parse candidate payload from research LLM output")

    def _render_candidate_output_reminder(
        self, target_names: list[str], attempt: int, max_attempts: int
    ) -> str:
        target_files = ", ".join(f"{name}.py" for name in target_names)
        return (
            f"Your previous response could not be parsed (attempt {attempt}/{max_attempts}).\n\n"
            "Return ONLY candidate files in this exact order:\n"
            f"{target_files}\n\n"
            "Required format for each file:\n"
            "### FILE: <name>.py\n"
            "```python\n"
            "<full file content>\n"
            "```\n\n"
            "Rules:\n"
            "- Include all designated files exactly once\n"
            "- Use the exact file names\n"
            "- Do not omit or rename files\n"
            "- Do not include prose after the final code block"
        )

    def _parse_named_file_blocks(self, text: str) -> dict[str, str]:
        pattern = re.compile(
            r"(?:^|\n)#{2,4}\s*FILE:\s*(train_\d+\.py)\s*\n```python\n(.*?)```",
            flags=re.DOTALL,
        )
        out: dict[str, str] = {}
        for match in pattern.finditer(text):
            filename = match.group(1).strip()
            code = match.group(2).strip()
            out[filename] = code
        return out

    def _extract_single_code_block_or_raw(self, text: str) -> str:
        blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
        if blocks:
            return blocks[0].strip()
        return text.strip()
