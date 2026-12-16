"""Single-stream latency benchmarking (TTFT, TPOT, ITL, E2E percentiles)."""

from __future__ import annotations

from llm_opt.backends.base import InferenceBackend
from llm_opt.config import WorkloadConfig
from llm_opt.metrics import LatencySummary, RequestSample, summarize_latency
from llm_opt.workloads import build_prompt_pool


def run_latency_benchmark(
    backend: InferenceBackend,
    workload: WorkloadConfig,
) -> LatencySummary:
    """Run warmup and single-stream latency measurements."""
    warmup_prompts = build_prompt_pool(
        num_prompts=workload.warmup_requests,
        target_tokens=workload.prompt_tokens,
        seed=workload.seed,
    )
    for prompt in warmup_prompts:
        backend.generate_stream(
            prompt=prompt,
            max_new_tokens=min(16, workload.max_new_tokens),
            temperature=workload.temperature,
        )

    eval_prompts = build_prompt_pool(
        num_prompts=workload.latency_requests,
        target_tokens=workload.prompt_tokens,
        seed=workload.seed + 100,
    )
    samples: list[RequestSample] = []
    for prompt in eval_prompts:
        sample = backend.generate_stream(
            prompt=prompt,
            max_new_tokens=workload.max_new_tokens,
            temperature=workload.temperature,
        )
        samples.append(sample)

    return summarize_latency(samples, concurrency=1)
