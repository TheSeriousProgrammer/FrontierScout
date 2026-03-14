# AutoParetoResearch - Implementation Plan

## Overview

Evolutionary ML research tool where an LLM iteratively improves model architecture, loss functions, and (optionally) hyperparameters while treating the training/evaluation pipeline as a black box.

---

## Core Concept

### Input

- `model_loss_and_hyperparams.py` - Seed file with model, loss, hyperparams (LLM mutates this)
- `train.py` - Training loop + custom metric evaluation (black box to LLM)

### Process (d generations)

1. LLM samples k variations of `model_loss_and_hyperparams.py`
2. Each variation evaluated by running fixed `train.py`
3. Top-k selected via softmax sampling with temperature on metric scores
4. Selected candidates passed to next generation
5. Repeat for d generations

### Output

- Best candidates after d generations
- Research notes (append-only markdown) documenting insights

---

## Key Design Decisions

| Aspect | Decision |
|--------|----------|
| Storage | File-based (JSON per candidate) |
| Execution | Sequential evaluation |
| LLM Provider | LiteLLM (any provider) |
| Notes | Markdown, append-only |
| Parents shown to LLM | All k + their scores |
| Mutation scope | Full (model, loss, ALL hyperparams including lr, optimizer) |
| Run ID | Auto-increment |
| Frozen params | None - full freedom |

---

## Naming Conventions

`model_loss_and_hyperparams.py` must export:

```python
# Required exports:
Model       # nn.Module subclass (or framework equivalent)
loss_fn     # Callable: loss_fn(pred, target) -> scalar
hyperparams # Dict with: lr, batch_size, optimizer, etc.
```

`train.py` must:

- Accept `--model_path` argument pointing to model code
- Print `METRIC: <value>` as final output line

---

## Directory Structure

```
AutoParetoResearch/
├── seed/
│   ├── model_loss_and_hyperparams.py
│   └── train.py
│
├── runs/
│   ├── run_001/
│   │   ├── config.yaml
│   │   ├── candidates/
│   │   │   ├── gen_0/
│   │   │   │   ├── cand_000.json
│   │   │   │   └── ...
│   │   │   └── gen_1/
│   │   ├── notes.md
│   │   └── best.json
│   └── run_002/
│
├── src/
│   ├── __init__.py
│   ├── config.py           # Load + validate config
│   ├── candidate.py        # Candidate dataclass + save/load
│   ├── pool.py             # CandidatePool class
│   ├── evaluator.py        # Run train.py, extract metric
│   ├── researcher.py       # LiteLLM mutation interface
│   ├── evolution.py        # Main evolutionary loop
│   └── utils.py            # Helpers (run_id, etc.)
│
├── main.py                 # CLI entry point
├── config.yaml             # Default config
├── requirements.txt
└── README.md
```

---

## Data Formats

### Candidate JSON

```json
{
  "id": "gen_2_cand_3",
  "generation": 2,
  "parent_ids": ["gen_1_cand_0", "gen_1_cand_2"],
  "code": "class Model(nn.Module): ...",
  "score": 0.847,
  "status": "success",
  "error_message": null,
  "created_at": "2024-03-11T14:30:52Z"
}
```

### Notes Markdown

```markdown
# Research Notes - Run 001

## Generation 0
**Timestamp:** 2024-03-11T14:30:00Z

### Results
- cand_000: 0.72 (baseline)
- cand_001: 0.75 (+0.03)
- cand_002: 0.68 (failed - OOM)

### Insights
- Larger batch size (64) caused OOM
- Adding dropout (0.3) improved generalization
- AdamW > Adam for this task

## Generation 1
**Timestamp:** 2024-03-11T14:45:00Z

### Results
...
```

---

## Configuration

```yaml
evolution:
  k: 5                      # candidates per generation
  d: 10                     # total generations
  temperature: 0.3          # softmax temperature for parent sampling

llm:
  model: "gpt-4"            # LiteLLM model string
  temperature: 0.7          # LLM sampling temp
  max_tokens: 4000

evaluation:
  timeout: 3600             # per candidate (seconds)
  metric_direction: "max"   # "max" or "min"

interface:
  model_class: "Model"
  loss_function: "loss_fn"
  hyperparams: "hyperparams"
  metric_prefix: "METRIC:"

paths:
  seed_model: "seed/model_loss_and_hyperparams.py"
  train_script: "seed/train.py"
  output_dir: "runs"
```

---

## Core Modules

### src/config.py

- Load YAML config
- Validate required fields
- Merge CLI overrides

### src/candidate.py

```python
@dataclass
class Candidate:
    id: str
    generation: int
    parent_ids: List[str]
    code: str
    score: Optional[float]
    status: str  # "pending", "success", "failed"
    error_message: Optional[str]
    created_at: str
    
    def save(self, path: Path)
    @classmethod
    def load(cls, path: Path) -> Candidate
```

### src/pool.py

```python
class CandidatePool:
    def __init__(self, run_dir: Path)
    def add(self, candidate: Candidate)
    def get_top_k(self, k: int, temperature: float) -> List[Candidate]
    def get_all(self) -> List[Candidate]
    def get_best(self) -> Candidate
    def save(self, candidate: Candidate)
    def load_generation(self, gen: int) -> List[Candidate]
```

### src/evaluator.py

```python
class Evaluator:
    def __init__(self, train_script: Path, timeout: int, metric_prefix: str)
    
    def evaluate(self, candidate: Candidate) -> float:
        # 1. Write code to temp file
        # 2. Run: python train.py --model_path <temp>
        # 3. Capture stdout/stderr
        # 4. Parse "METRIC: <value>" from output
        # 5. Return score or raise on error/timeout
```

### src/researcher.py

```python
class Researcher:
    def __init__(self, model: str, temperature: float, max_tokens: int)
    
    def generate_candidates(
        self, 
        k: int,
        parents: List[Candidate],
        notes: str,
        naming_conventions: dict
    ) -> List[str]:
        # Returns k code strings
    
    def update_notes(
        self,
        notes: str,
        generation: int,
        candidates: List[Candidate]
    ) -> str:
        # Returns appended notes (append-only)
```

### src/evolution.py

```python
class EvolutionEngine:
    def __init__(self, config: Config)
    
    def run(self) -> Candidate:
        notes = load_notes()
        pool = CandidatePool(run_dir)
        
        # Generation 0: seed
        seed_code = load_seed()
        candidates = [Candidate(generation=0, code=seed_code, ...)]
        
        for gen in range(config.d):
            # Evaluate all pending
            for c in candidates:
                c.score = evaluator.evaluate(c)
                pool.save(c)
            
            # Update notes (LLM sees results)
            notes = researcher.update_notes(notes, gen, candidates)
            save_notes(notes)
            
            # Sample parents with temperature
            parents = pool.get_top_k(config.k, config.temperature)
            
            # Generate next generation
            if gen < config.d - 1:
                codes = researcher.generate_candidates(k, parents, notes, ...)
                candidates = [
                    Candidate(generation=gen+1, code=code, parent_ids=[p.id for p in parents])
                    for code in codes
                ]
        
        return pool.get_best()
```

---

## LLM Prompts

### Candidate Generation

```
You are an ML researcher optimizing a model.

## Naming Conventions
Your code MUST export:
- `Model`: Model class
- `loss_fn`: Loss function
- `hyperparams`: Dict with lr, batch_size, optimizer, etc.

## Current Best Candidates
{for each parent}
Score: {score}
Code:
```

{code}

```
{endfor}

## Research Notes (read-only)
{notes}

## Task
Generate {k} NEW candidate code files. Each should be a creative variation 
combining ideas from the best candidates and research notes.

Return JSON array:
[
  {"id": "cand_0", "code": "<full python code>"},
  {"id": "cand_1", "code": "<full python code>"},
  ...
]
```

### Notes Update

```
## Previous Notes
{existing_notes}

## Generation {n} Results
{for each candidate}
- {id}: {score} {if failed: "({error_message})"}
{endfor}

## Task
Append a new "## Generation {n}" section summarizing results and insights.
IMPORTANT: DO NOT modify previous sections - only append new content.

Format:
## Generation {n}
**Timestamp:** {now}

### Results
- candidate scores

### Insights
- What worked
- What didn't work
- Ideas for next iteration
```

---

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Syntax error in generated code | `status=failed`, score=-inf |
| Training OOM/divergence | `status=failed`, score=-inf |
| Timeout exceeded | Kill process, `status=failed` |
| Metric not found in output | `status=failed`, parse error |
| LiteLLM API error | Retry with exponential backoff (3 attempts) |
| All candidates fail in generation | Log warning, continue with random sampling |

---

## CLI Interface

```bash
# Initialize new project with templates
python main.py --init

# Start new run
python main.py --config config.yaml

# Resume existing run
python main.py --resume run_005

# List all runs
python main.py --list

# Show best candidate from run
python main.py --best run_005

# Show candidate details
python main.py --show run_005/gen_2/cand_003.json
```

---

## Implementation Order

1. **Core data structures**
   - `src/config.py`
   - `src/candidate.py`
   - `src/utils.py`

2. **Pool management**
   - `src/pool.py`

3. **Evaluator**
   - `src/evaluator.py`
   - Subprocess isolation
   - Metric extraction

4. **Researcher**
   - `src/researcher.py`
   - LiteLLM integration
   - Prompt templates

5. **Evolution loop**
   - `src/evolution.py`

6. **CLI**
   - `main.py`
   - `--init` template generation

7. **Seed templates**
   - `seed/model_loss_and_hyperparams.py` (example)
   - `seed/train.py` (example)

8. **Testing**
   - Unit tests for core modules
   - Integration test with dummy seed

---

## Future Enhancements

1. **Parallel execution** - Multi-GPU support with job queue
2. **Multi-metric pareto front** - Optimize multiple objectives
3. **Diversity tracking** - Penalize similar candidates
4. **Early stopping** - Stop if no improvement for N generations
5. **Budget enforcement** - Max compute hours / cost
6. **Human-in-the-loop** - Pause for review between generations
7. **Ensemble creation** - Combine top candidates at end
8. **Benchmarking** - Compare vs Optuna, random search

---

## Requirements

```
litellm>=1.0.0
pyyaml>=6.0
pydantic>=2.0
```

---

## Success Metrics

- LLM generates valid code >80% of the time
- Finds improvement over seed within 3 generations
- Runs complete without human intervention
- Notes provide useful insights for understanding results
