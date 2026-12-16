"""Sliding-window WikiText-2 perplexity evaluation."""

from __future__ import annotations

import math
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from llm_opt.backends.base import InferenceBackend


def evaluate_wikitext2_perplexity(
    backend: InferenceBackend,
    model_id: str,
    max_samples: int = 40,
    max_length: int = 512,
    stride: int = 256,
) -> float | None:
    """Evaluate sliding-window perplexity on WikiText-2 test split."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [row["text"] for row in dataset if row["text"].strip()]
    joined = "\n\n".join(texts[:max_samples])

    tokenizer: Any = getattr(backend, "tokenizer", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    token_ids: list[int] = tokenizer.encode(joined, add_special_tokens=False)
    if len(token_ids) < 2:
        return None

    total_nll = 0.0
    total_tokens = 0

    for begin in range(0, len(token_ids) - 1, stride):
        end = min(begin + max_length, len(token_ids))
        window = token_ids[begin:end]
        if len(window) < 2:
            break
        result = backend.compute_text_nll(window)
        if result is None:
            return None
        window_nll, window_tokens = result
        total_nll += window_nll
        total_tokens += window_tokens
        if end == len(token_ids):
            break

    if total_tokens == 0:
        return None
    ppl = math.exp(total_nll / total_tokens)
    return round(ppl, 4)
