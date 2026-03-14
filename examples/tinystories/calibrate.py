from __future__ import annotations

import argparse
import importlib.util
import itertools
import os
import time
from pathlib import Path
from typing import Any, Callable, cast

import torch
import torch.nn as nn
from datasets import load_dataset
from dotenv import load_dotenv
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from autopareto import AutoParetoStudy, MetricDirection, MetricSpec, StudySettings


DATASET_NAME = "roneneldan/TinyStories-33M"
TOKENIZER_NAME = "TinyLlama/TinyLlama_v1.1"
CONTEXT_LENGTH = 1024

LR = 3e-4
BATCH_SIZE = 8
MAX_TRAIN_STEPS = 40

BENCHMARK_MODELS = [
    "openai/gpt-5.3-codex",
    "openai/gpt-5.2-codex",
    "z-ai/glm-5",
    "moonshotai/kimi-k2-thinking",
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-opus-4.5",
    "anthropic/claude-opus-4.6",
    "anthropic/claude-sonnet-4.5",
    "x-ai/grok-code-fast-1",
]

TOKENIZER: PreTrainedTokenizerBase | None = None


def _load_candidate_module(model_path: Path):
    spec = importlib.util.spec_from_file_location("candidate_module", str(model_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_candidate_api(
    model_path: Path,
) -> tuple[Callable[[], nn.Module], Callable[..., Any]]:
    module = _load_candidate_module(model_path)
    build_model = cast(
        Callable[[], nn.Module] | None, getattr(module, "build_model", None)
    )
    if not callable(build_model):
        raise ValueError("Candidate must define callable build_model()")
    loss = cast(Callable[..., Any] | None, getattr(module, "loss_fn", None))
    if not callable(loss):
        raise ValueError("Candidate must define callable loss_fn")
    return build_model, loss


def _build_model_or_raise(build_model_fn: Callable[[], nn.Module]) -> nn.Module:
    model = build_model_fn()
    if not isinstance(model, nn.Module):
        raise TypeError("build_model() must return torch.nn.Module")
    return model


def _load_text_samples(
    train_count: int, eval_count: int
) -> tuple[list[str], list[str]]:
    stream = load_dataset(DATASET_NAME, split="train", streaming=True)
    records = list(itertools.islice(stream, train_count + eval_count))
    train_records = records[:train_count]
    eval_records = records[train_count : train_count + eval_count]

    train_texts = [str(item.get("text", "")).strip() for item in train_records]
    eval_texts = [str(item.get("text", "")).strip() for item in eval_records]

    train_texts = [text for text in train_texts if text]
    eval_texts = [text for text in eval_texts if text]

    if not train_texts:
        raise RuntimeError("TinyStories streaming load returned no train text samples")
    if not eval_texts:
        eval_texts = train_texts[: max(1, min(16, len(train_texts)))]
    return train_texts, eval_texts


def _load_tokenizer() -> PreTrainedTokenizerBase:
    global TOKENIZER
    if TOKENIZER is not None:
        return TOKENIZER

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token
    TOKENIZER = tokenizer
    return TOKENIZER


def _tokenize_to_dataset(
    texts: list[str], tokenizer: PreTrainedTokenizerBase
) -> TensorDataset:
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=CONTEXT_LENGTH,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    return TensorDataset(input_ids, attention_mask)


def _seq_loss(
    logits: torch.Tensor, input_ids: torch.Tensor, loss_fn: Callable[..., Any]
) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
    shift_labels = input_ids[:, 1:].contiguous().view(-1)
    return cast(torch.Tensor, loss_fn(shift_logits, shift_labels))


def _next_token_loss(
    model: nn.Module, loss_fn: Callable[..., Any], loader: DataLoader, device: str
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for input_ids, attention_mask in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = _seq_loss(outputs.logits, input_ids, loss_fn)
            token_count = int((input_ids[:, 1:]).numel())
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count

    if total_tokens == 0:
        return 0.0
    return total_loss / total_tokens


def _measure_cpu_generation_speed(
    model: nn.Module, tokenizer: PreTrainedTokenizerBase, prompt: str
) -> float:
    cpu_model = cast(Any, model.to("cpu"))
    cpu_model.eval()

    encoded = tokenizer(
        prompt,
        truncation=True,
        max_length=CONTEXT_LENGTH,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")

    with torch.no_grad():
        _ = cpu_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    with torch.no_grad():
        start = time.perf_counter()
        output_ids = cpu_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        elapsed = time.perf_counter() - start

    generated_tokens = int(output_ids.shape[1] - input_ids.shape[1])
    if elapsed <= 0 or generated_tokens <= 0:
        return 0.0
    return generated_tokens / elapsed


def _evaluate_with_builder(
    build_model_fn: Callable[[], nn.Module],
    loss_fn: Callable[..., Any],
    train_examples: int,
    eval_examples: int,
) -> dict[str, float]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _build_model_or_raise(build_model_fn).to(device)
    tokenizer = _load_tokenizer()

    if hasattr(model, "config") and getattr(model.config, "vocab_size", None):
        model_vocab = int(getattr(model.config, "vocab_size"))
        tokenizer_vocab = int(len(tokenizer))
        if model_vocab != tokenizer_vocab and hasattr(model, "resize_token_embeddings"):
            cast(Any, model).resize_token_embeddings(tokenizer_vocab)

    train_texts, eval_texts = _load_text_samples(train_examples, eval_examples)
    train_dataset = _tokenize_to_dataset(train_texts, tokenizer)
    eval_dataset = _tokenize_to_dataset(eval_texts, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()
    for step, (input_ids, attention_mask) in enumerate(train_loader):
        if step >= MAX_TRAIN_STEPS:
            break
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = _seq_loss(outputs.logits, input_ids, loss_fn)
        loss.backward()
        optimizer.step()

    next_token_loss = _next_token_loss(model, loss_fn, eval_loader, device)
    cpu_tokens_per_sec = _measure_cpu_generation_speed(
        model, tokenizer, "Once upon a time in a small village"
    )
    return {
        "next_token_loss": float(next_token_loss),
        "cpu_tokens_per_sec": float(cpu_tokens_per_sec),
    }


def evaluate(candidate_path: Path, full_eval: bool = False) -> dict[str, float]:
    build_model_fn, loss_fn = _load_candidate_api(candidate_path)
    train_examples, eval_examples = (384, 96) if full_eval else (96, 32)
    return _evaluate_with_builder(
        build_model_fn,
        loss_fn,
        train_examples=train_examples,
        eval_examples=eval_examples,
    )


def quick_evaluate_fn(candidate_path: Path) -> dict[str, float]:
    return evaluate(candidate_path, full_eval=False)


def evaluate_fn(candidate_path: Path) -> dict[str, float]:
    return evaluate(candidate_path, full_eval=True)


def _run_single_study(
    model_name: str, generations: int, repeat_eval: int, full_eval: bool, verbose: bool
) -> None:
    evaluate = evaluate_fn if full_eval else quick_evaluate_fn
    settings = StudySettings(
        study_name=f"tinystories_calibrate_{model_name.replace('/', '_')}",
        seed_file="examples/tinystories/model_loss.py",
        evaluate_fn=evaluate,
        metrics=[
            MetricSpec(
                metric_name="next_token_loss",
                metric_description="Average next-token prediction loss on TinyStories",
                metric_direction=MetricDirection.minimize,
            ),
            MetricSpec(
                metric_name="cpu_tokens_per_sec",
                metric_description="CPU generation throughput (tokens/sec) for one prompt",
                metric_direction=MetricDirection.maximize,
            ),
        ],
        generations=generations,
        candidates_per_generation=5,
        parent_pool_size=6,
        parent_sample_size=3,
        parent_temperature=0.1,
        repeat_eval=repeat_eval,
        max_fix_retries=1,
        experiments_recent_entries=8,
        verbose=verbose,
        research_model=model_name,
        summarizer_model=model_name,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        llm_api_key=os.getenv("LLM_API_KEY"),
    )

    print(f"\n=== Running TinyStories study for model: {model_name} ===")
    study = AutoParetoStudy(settings)
    trials = study.optimize()

    successes = [t for t in trials if t.status.value == "success"]
    best = study.best_trials(successes)
    print(f"Pareto frontier size for {model_name}: {len(best)}")
    for trial in best:
        print(f"- {trial.candidate_name}: {trial.metric_values}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TinyStories AutoPareto studies")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run all benchmark models sequentially",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Single model to run when --benchmark is not enabled",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=5,
        help="Number of generations per study",
    )
    parser.add_argument(
        "--repeat-eval",
        type=int,
        default=3,
        help="Repeat each candidate evaluation this many times and average",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Use larger TinyStories train/eval subsets",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose study logging",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = _parse_args()

    if args.benchmark:
        models = BENCHMARK_MODELS
    else:
        chosen_model = (
            args.model or os.getenv("AUTOPARETO_MODEL") or "openai/gpt-5.3-codex"
        )
        models = [chosen_model]

    for model_name in models:
        _run_single_study(
            model_name=model_name,
            generations=args.generations,
            repeat_eval=args.repeat_eval,
            full_eval=args.full_eval,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
