# AutoPareto

AutoPareto is an Optuna-like orchestration library for iterative ML research where an LLM proposes candidate model/loss files and a user-provided Python `evaluate()` function scores each candidate.

This project was 99% written with the OpenCode harness using the GPT-5.3 Codex model.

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
  - `web_search` via `ddgs` (`bing` or `duckduckgo` backend)
  - `webfetch` via `requests` + `markdownify`
- Research generation uses an agentic tool-calling loop and can browse docs when needed
- Prompt templates are isolated Jinja files under `src/autopareto/prompts/`

## Quick start

```bash
uv run python examples/cifar10/calibrate.py
```

Set LLM credentials via `.env` or env vars:

```bash
export LLM_API_KEY="<your-key>"
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export AUTOPARETO_MODEL="openai/gpt-5.3-codex"
```

## CIFAR examples

- CIFAR-10 single model run:

```bash
uv run python examples/cifar10/calibrate.py --model openai/gpt-5.3-codex
```

- CIFAR-10 benchmark mode (all configured models, 5 generations, repeat_eval=3 by default):

```bash
uv run python examples/cifar10/calibrate.py --benchmark
```

- CIFAR-100 single model run:

```bash
uv run python examples/cifar100/calibrate.py --model openai/gpt-5.3-codex
```

- CIFAR-100 benchmark mode:

```bash
uv run python examples/cifar100/calibrate.py --benchmark
```

Seed files:

- `examples/cifar10/model_loss.py`
- `examples/cifar100/model_loss.py`

## TinyStories text-generation example

This example uses `roneneldan/TinyStories-33M` with a Llama-style sub-10M causal LM seed and optimizes a two-metric objective:

- `next_token_loss` (minimize)
- `cpu_tokens_per_sec` (maximize)

Run single model:

```bash
uv run python examples/tinystories/calibrate.py --model openai/gpt-5.3-codex
```

Run benchmark mode:

```bash
uv run python examples/tinystories/calibrate.py --benchmark
```
