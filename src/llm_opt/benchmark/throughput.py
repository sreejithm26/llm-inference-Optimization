"""Concurrent serving throughput & tail-latency sweep."""

from __future__ import annotations

from llm_opt.backends.base import InferenceBackend
from llm_opt.config import WorkloadConfig
from llm_opt.metrics import LatencySummary, ThroughputSummary, summarize_latency
from llm_opt.workloads import build_prompt_pool


def run_throughput_sweep(
    backend: InferenceBackend,
    workload: WorkloadConfig,
) -> tuple[list[ThroughputSummary], list[LatencySummary]]:
    """Measure output tok/s, req/s, and latency across all configured concurrency levels."""
    throughputs: list[ThroughputSummary] = []
    latencies: list[LatencySummary] = []

    for concurrency in workload.concurrency_levels:
        prompts = build_prompt_pool(
            num_prompts=workload.requests_per_concurrency,
            target_tokens=workload.prompt_tokens,
            seed=workload.seed + concurrency * 17,
        )
        samples, wall_time_s = backend.run_concurrent(
            prompts=prompts,
            max_new_tokens=workload.max_new_tokens,
            concurrency=concurrency,
            temperature=workload.temperature,
        )

        total_prompt = sum(s.prompt_tokens for s in samples)
        total_output = sum(s.output_tokens for s in samples)
        safe_wall = max(1e-6, wall_time_s)

        throughputs.append(
            ThroughputSummary(
                concurrency=concurrency,
                total_requests=len(samples),
                total_prompt_tokens=total_prompt,
                total_output_tokens=total_output,
                wall_time_s=round(safe_wall, 3),
                output_tokens_per_sec=round(total_output / safe_wall, 2),
                total_tokens_per_sec=round((total_prompt + total_output) / safe_wall, 2),
                requests_per_sec=round(len(samples) / safe_wall, 3),
            )
        )
        latencies.append(summarize_latency(samples, concurrency=concurrency))

    return throughputs, latencies
