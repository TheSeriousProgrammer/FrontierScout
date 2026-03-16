from __future__ import annotations

import argparse
import importlib.util
import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, cast

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from autopareto import AutoParetoStudy, MetricDirection, MetricSpec, StudySettings


DATASET_NAME = "roneneldan/TinyStories"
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


def load_candidate(
    candidate_path: Path,
) -> tuple[Callable[[], torch.nn.Module], Callable[..., Any]]:
    spec = importlib.util.spec_from_file_location(
        "candidate_module", str(candidate_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load candidate from {candidate_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_module"] = module
    spec.loader.exec_module(module)
    return (
        cast(Callable[[], torch.nn.Module], module.build_model),
        cast(Callable[..., Any], module.loss_fn),
    )


def load_tokenizer() -> PreTrainedTokenizerBase:
    global TOKENIZER
    if TOKENIZER is None:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<pad>"
        TOKENIZER = tokenizer
    return cast(PreTrainedTokenizerBase, TOKENIZER)


def load_texts(train_count: int, eval_count: int) -> tuple[list[str], list[str]]:
    records = list(
        itertools.islice(
            load_dataset(DATASET_NAME, split="train", streaming=True),
            train_count + eval_count,
        )
    )
    train_texts = [
        str(x.get("text", "")).strip()
        for x in records[:train_count]
        if str(x.get("text", "")).strip()
    ]
    eval_texts = [
        str(x.get("text", "")).strip()
        for x in records[train_count : train_count + eval_count]
        if str(x.get("text", "")).strip()
    ]
    if not eval_texts:
        eval_texts = train_texts[: max(1, min(16, len(train_texts)))]
    return train_texts, eval_texts


def tokenize(texts: list[str], tokenizer: PreTrainedTokenizerBase) -> TensorDataset:
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=CONTEXT_LENGTH,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = cast(torch.Tensor, encoded["input_ids"])
    attention_mask = cast(torch.Tensor, encoded["attention_mask"])
    return TensorDataset(input_ids, attention_mask)


def sequence_loss(
    logits: torch.Tensor, input_ids: torch.Tensor, loss_fn: Callable[..., Any]
) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
    shift_labels = input_ids[:, 1:].contiguous().view(-1)
    return cast(torch.Tensor, loss_fn(shift_logits, shift_labels))


def evaluate(candidate_path: Path, full_eval: bool = False) -> dict[str, float]:
    build_model, loss_fn = load_candidate(candidate_path)
    train_examples, eval_examples = (384, 96) if full_eval else (96, 32)

    tokenizer = load_tokenizer()
    train_texts, eval_texts = load_texts(train_examples, eval_examples)
    train_loader = DataLoader(
        tokenize(train_texts, tokenizer), batch_size=BATCH_SIZE, shuffle=True
    )
    eval_loader = DataLoader(
        tokenize(eval_texts, tokenizer), batch_size=BATCH_SIZE, shuffle=False
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    if hasattr(model, "resize_token_embeddings") and hasattr(model, "config"):
        vocab_size = int(getattr(model.config, "vocab_size", 0))
        if vocab_size != len(tokenizer):
            cast(Any, model).resize_token_embeddings(len(tokenizer))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()
    for step, (input_ids, attention_mask) in enumerate(train_loader):
        if step >= MAX_TRAIN_STEPS:
            break
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = sequence_loss(outputs.logits, input_ids, loss_fn)
        loss.backward()
        optimizer.step()

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for input_ids, attention_mask in eval_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = sequence_loss(outputs.logits, input_ids, loss_fn)
            tokens = int(input_ids[:, 1:].numel())
            total_loss += float(loss.item()) * tokens
            total_tokens += tokens
    next_token_loss = total_loss / max(total_tokens, 1)

    prompt = tokenizer(
        "Once upon a time in a small village",
        truncation=True,
        max_length=CONTEXT_LENGTH,
        return_tensors="pt",
    )
    prompt_input_ids = cast(torch.Tensor, prompt["input_ids"])
    prompt_attention_mask = cast(torch.Tensor | None, prompt.get("attention_mask"))
    cpu_model = cast(Any, model.to("cpu")).eval()
    with torch.no_grad():
        _ = cpu_model.generate(
            input_ids=prompt_input_ids,
            attention_mask=prompt_attention_mask,
            max_new_tokens=32,
            do_sample=False,
            use_cache=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        start = time.perf_counter()
        out = cpu_model.generate(
            input_ids=prompt_input_ids,
            attention_mask=prompt_attention_mask,
            max_new_tokens=32,
            do_sample=False,
            use_cache=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        elapsed = time.perf_counter() - start
    generated_tokens = int(out.shape[1] - prompt_input_ids.shape[1])
    cpu_tokens_per_sec = (
        0.0 if elapsed <= 0 or generated_tokens <= 0 else generated_tokens / elapsed
    )

    return {
        "next_token_loss": float(next_token_loss),
        "cpu_tokens_per_sec": float(cpu_tokens_per_sec),
    }


def quick_evaluate_fn(candidate_path: Path) -> dict[str, float]:
    return evaluate(candidate_path, full_eval=False)


def evaluate_fn(candidate_path: Path) -> dict[str, float]:
    return evaluate(candidate_path, full_eval=True)


def make_study(
    model_name: str, generations: int, repeat_eval: int, full_eval: bool, verbose: bool
) -> AutoParetoStudy:
    evaluator = evaluate_fn if full_eval else quick_evaluate_fn
    settings = StudySettings(
        study_name=f"tinystories_calibrate_{model_name.replace('/', '_')}",
        seed_file="examples/tinystories/model_loss.py",
        evaluate_fn=evaluator,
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
    return AutoParetoStudy(settings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TinyStories AutoPareto example")
    parser.add_argument(
        "--benchmark", action="store_true", help="Run all benchmark models"
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--repeat-eval", type=int, default=3)
    parser.add_argument("--full-eval", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    models = (
        BENCHMARK_MODELS
        if args.benchmark
        else [args.model or os.getenv("AUTOPARETO_MODEL", "openai/gpt-5.3-codex")]
    )

    for model_name in models:
        print(f"\n=== TinyStories | {model_name} ===")
        study = make_study(
            model_name, args.generations, args.repeat_eval, args.full_eval, args.verbose
        )
        trials = study.optimize()
        successful = [t for t in trials if t.status.value == "success"]
        frontier = study.best_trials(successful)
        print(f"Frontier size: {len(frontier)}")
        for t in frontier:
            print(f"- {t.candidate_name}: {t.metric_values}")


if __name__ == "__main__":
    main()
