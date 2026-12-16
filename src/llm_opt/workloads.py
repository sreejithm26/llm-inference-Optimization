"""Standardized prompt workload generation for fair cross-engine benchmarks."""

from __future__ import annotations

import random

_BASE_TOPICS = [
    "Explain how paged attention reduces GPU KV-cache fragmentation during batched LLM serving.",
    "Compare weight-only INT4 AWQ quantization with W8A8 SmoothQuant on memory-bandwidth-bound decode.",
    "Describe the difference between time-to-first-token (TTFT) and time-per-output-token (TPOT).",
    "Summarize why continuous batching improves GPU utilization over static request batching.",
    "Explain how TensorRT-LLM fuses QKV projections and FlashAttention kernels into a single engine.",
    "Discuss the accuracy vs throughput tradeoffs of FP8 E4M3 quantization on Ada and Hopper GPUs.",
    "Explain why autoregressive LLM decoding is memory-bandwidth bound at batch size 1.",
    "Describe how speculative decoding accelerates generation without changing the target distribution.",
]

_FILLER_CLAUSE = (
    "Consider prefill compute intensity, KV-cache capacity limits, CUDA kernel launch overhead, "
    "tensor core utilization, activation outliers, and tail latency under concurrent traffic. "
)


def build_prompt_pool(
    num_prompts: int,
    target_tokens: int = 128,
    seed: int = 42,
) -> list[str]:
    """Generate deterministic prompts padded near `target_tokens` (~4 chars/token)."""
    rng = random.Random(seed)
    target_chars = max(64, target_tokens * 4)
    prompts: list[str] = []

    for i in range(num_prompts):
        topic = _BASE_TOPICS[i % len(_BASE_TOPICS)]
        parts = [f"Question {i + 1}: {topic}"]
        while sum(len(p) for p in parts) < target_chars:
            parts.append(_FILLER_CLAUSE)
            if rng.random() < 0.3:
                parts.append(f"Provide concrete systems engineering examples (case {i + 1}).")
        text = " ".join(parts)[:target_chars]
        prompts.append(text)

    return prompts
