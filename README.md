# AutoPareto

AutoPareto is an Optuna-like orchestration library for iterative ML research where an LLM proposes candidate model/loss files and a user-provided Python `evaluate()` function scores each candidate.

## Install (uv)

```bash
uv sync
```

For CIFAR-10 example dependencies:

```bash
uv sync --extra examples
```

## Key behavior

- Study artifacts are stored under `runs/<study_name>/`
- Candidate code is saved as Python files (for example `train_000123.py`)
- Trial metadata is stored in JSON without embedding source code
- Candidate files only define model/loss; training hyperparameters live inside your `evaluate()` implementation
- `experiments.md` is append-only and used as rolling memory
- Optional web tools:
  - `web_search` via `ddgs` (`google`, `duckduckgo`, or `bing` backend)
  - `webfetch` via `requests` + `markdownify`
- Research generation uses an agentic tool-calling loop and can browse docs when needed
- Prompt templates are isolated Jinja files under `src/autopareto/prompts/`

## Quick start

```bash
uv run python calibrate.py
```

Set LLM credentials via `.env` or env vars:

```bash
export LLM_API_KEY="<your-key>"
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export AUTOPARETO_MODEL="openai/gpt-5.1-codex-mini"
```

## CIFAR-10 example

See `calibrate.py` and `examples/cifar10/model_loss.py`.
