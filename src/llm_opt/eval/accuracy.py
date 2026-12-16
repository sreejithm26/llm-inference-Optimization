"""Downstream reasoning & knowledge accuracy evaluation (GSM8K and MMLU subsets)."""

from __future__ import annotations

import re
from typing import Any

from datasets import load_dataset

from llm_opt.backends.base import InferenceBackend

_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from model output or gold solution."""
    if "####" in text:
        after = text.split("####")[-1].strip()
        matches = _NUMBER_RE.findall(after)
        if matches:
            return matches[0].replace(",", "")

    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        matches = _NUMBER_RE.findall(boxed[-1])
        if matches:
            return matches[-1].replace(",", "")

    matches = _NUMBER_RE.findall(text)
    if matches:
        return matches[-1].replace(",", "")
    return None


def _normalize_num_str(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def evaluate_gsm8k(
    backend: InferenceBackend,
    num_samples: int = 30,
    max_new_tokens: int = 256,
) -> tuple[float, int, int]:
    """Evaluate exact-match accuracy on GSM8K test subset."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    subset = list(ds.select(range(min(num_samples, len(ds)))))

    prompts = [
        (
            "Solve the math problem step by step and end your final line with `#### <number>`.\n\n"
            f"Question: {row['question']}\nAnswer:"
        )
        for row in subset
    ]
    generations = backend.generate_batch_texts(
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )

    correct = 0
    for row, pred_text in zip(subset, generations):
        gold = _normalize_num_str(extract_gsm8k_answer(row["answer"]))
        pred = _normalize_num_str(extract_gsm8k_answer(pred_text))
        if gold is not None and pred is not None and abs(gold - pred) < 1e-4:
            correct += 1

    total = len(subset)
    acc = round((correct / total) * 100.0, 2) if total > 0 else 0.0
    return acc, correct, total


def evaluate_mmlu(
    backend: InferenceBackend,
    num_samples: int = 40,
    subject: str = "high_school_computer_science",
) -> float:
    """Evaluate multiple-choice accuracy on an MMLU subject subset."""
    ds = load_dataset("cais/mmlu", subject, split="test")
    subset = list(ds.select(range(min(num_samples, len(ds)))))
    letters = ["A", "B", "C", "D"]

    prompts: list[str] = []
    for row in subset:
        choices = "\n".join(
            f"{letters[i]}. {choice}" for i, choice in enumerate(row["choices"])
        )
        prompts.append(
            "Answer the multiple-choice question with only the single letter (A, B, C, or D).\n\n"
            f"Question: {row['question']}\n{choices}\nAnswer:"
        )

    generations = backend.generate_batch_texts(
        prompts,
        max_new_tokens=8,
        temperature=0.0,
    )

    correct = 0
    for row, pred_text in zip(subset, generations):
        gold_letter = letters[int(row["answer"])]
        match = re.search(r"\b([ABCD])\b", pred_text.strip().upper())
        pred_letter = match.group(1) if match else ""
        if pred_letter == gold_letter:
            correct += 1

    return round((correct / len(subset)) * 100.0, 2) if subset else 0.0
