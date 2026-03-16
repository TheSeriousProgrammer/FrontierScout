# FrontierScout

FrontierScout is an Optuna-like orchestration library for iterative Network Architecture ML research where an Research Agent proposes candidate model/loss code and your Python `evaluate()` function scores each candidate. It manages generations, retries, and Pareto-frontier tracking so you can run multi-metric experiments without writing the loop yourself.

## How the researcher works

FrontierScout uses a researcher agent to propose new candidate files. In each generation run the agent does the following:

- Reads the study prompt (metrics, parent snippets, and rolling lessons).
- Optionally calls `web_search` and `webfetch` to explore external ideas and docs.
- Returns multiple code-only candidate files for evaluation (each one exploring different model ideas ) .
- User provided evaluation code is run against the candidates to compute the metrics and to update the pareto frontier.
- Updates the rolling lessons so that the next generation (iteration of research) can build on top of it and avoid the mistakes it realized

Web tools are optional; install them only if you want live research:

```bash
uv sync --extra web
```

## Install

```bash
uv sync
```

For example dependencies (datasets + torch stack):

```bash
uv sync --extra examples
```

## Minimal example

```python
from pathlib import Path

from frontierscout import FrontierScoutStudy, MetricDirection, MetricSpec, StudySettings


def evaluate(candidate_path: Path) -> dict[str, float]:
    # Load and evaluate the candidate model/loss from candidate_path.
    # Return a dict of metrics by name.
    return {
        "accuracy": 0.75,
        "latency_ms": 12.3,
    }


settings = StudySettings(
    study_name="demo_frontierscout",
    seed_file="examples/cifar10/model_loss.py",
    evaluate_fn=evaluate,
    metrics=[
        MetricSpec(
            metric_name="accuracy",
            metric_description="Validation accuracy",
            metric_direction=MetricDirection.maximize,
        ),
        MetricSpec(
            metric_name="latency_ms",
            metric_description="Inference latency (ms)",
            metric_direction=MetricDirection.minimize,
        ),
    ],
    generations=2,
    candidates_per_generation=3,
    parent_pool_size=4,
    parent_sample_size=2,
    parent_temperature=0.5,
    repeat_eval=1,
    max_fix_retries=1,
    verbose=True,
    research_model="openai/gpt-5.3-codex",
    llm_base_url="https://openrouter.ai/api/v1",
    llm_api_key=None,
)

study = FrontierScoutStudy(settings)
trials = study.optimize()
frontier = study.best_trials(trials)
print([t.candidate_name for t in frontier])
```

## Notes

- Study artifacts are stored under `runs/<study_name>/`.
- Rolling memory is stored in `runs/<study_name>/meta/rolling_lessons.md`.
- Prompt templates live in `src/frontierscout/prompts/`.

## Scope for improvement

- Better agent harness (richer tool orchestration and traceability).
- Multi-level Pareto frontier tracking for fast proxy evals vs. full evals.
- Multi-agent research (dedicated agents per exploration dimension).
- Better documentation
- Soon will publish the same as a pypi repo !! (Requires a bit more testing)
- Add multi file model code editing capabilities
## License

AGPL-3.0-only. See `LICENSE`.

The project was architected and debugged by me, but to be fair it was 99% written by OpenCode Harness with GPT 5.3 and 5.2 Codex (if i had coded this myself it would have required 4-5 days, but with codex it took only 2 days)
