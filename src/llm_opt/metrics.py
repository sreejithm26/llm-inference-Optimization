"""Structured metric schemas and statistical aggregation helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class RequestSample:
    """Per-request timing trace collected during inference."""

    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    e2e_latency_ms: float
    itl_ms_list: list[float] = field(default_factory=list)

    @property
    def tpot_ms(self) -> float:
        """Time per output token excluding first token (ms/tok)."""
        if self.output_tokens <= 1:
            return 0.0
        decode_ms = max(0.0, self.e2e_latency_ms - self.ttft_ms)
        return decode_ms / (self.output_tokens - 1)


@dataclass
class LatencySummary:
    """Aggregated latency distribution for single-stream or concurrent runs."""

    concurrency: int
    num_requests: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_p99_ms: float


@dataclass
class ThroughputSummary:
    """System-level throughput at a given concurrency level."""

    concurrency: int
    total_requests: int
    total_prompt_tokens: int
    total_output_tokens: int
    wall_time_s: float
    output_tokens_per_sec: float
    total_tokens_per_sec: float
    requests_per_sec: float


@dataclass
class MemorySummary:
    """GPU VRAM footprint and peak utilization metrics."""

    model_load_vram_mb: float
    peak_vram_mb: float
    device_total_vram_mb: float
    nvml_peak_used_mb: float


@dataclass
class AccuracySummary:
    """Quality preservation metrics relative to FP16 baseline."""

    wikitext2_perplexity: float | None = None
    gsm8k_accuracy: float | None = None
    gsm8k_correct: int | None = None
    gsm8k_total: int | None = None
    mmlu_accuracy: float | None = None


@dataclass
class BenchmarkResult:
    """Full benchmark record for one (engine, model, quantization) target."""

    target_name: str
    engine: str
    model_id: str
    quantization: str
    dtype: str
    gpu_name: str
    compute_capability: str
    status: str  # "ok", "skipped", "error"
    error_message: str | None = None
    single_stream_latency: LatencySummary | None = None
    throughput_sweep: list[ThroughputSummary] = field(default_factory=list)
    latency_by_concurrency: list[LatencySummary] = field(default_factory=list)
    memory: MemorySummary | None = None
    accuracy: AccuracySummary | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


def summarize_latency(samples: list[RequestSample], concurrency: int) -> LatencySummary:
    """Compute percentile latency statistics from RequestSample items."""
    if not samples:
        raise ValueError("Cannot summarize empty sample list.")

    ttfts = np.array([s.ttft_ms for s in samples], dtype=np.float64)
    tpots = np.array([s.tpot_ms for s in samples], dtype=np.float64)
    e2es = np.array([s.e2e_latency_ms for s in samples], dtype=np.float64)
    all_itls = [v for s in samples for v in s.itl_ms_list]
    itls = np.array(all_itls if all_itls else tpots, dtype=np.float64)

    return LatencySummary(
        concurrency=concurrency,
        num_requests=len(samples),
        ttft_p50_ms=round(float(np.percentile(ttfts, 50)), 2),
        ttft_p95_ms=round(float(np.percentile(ttfts, 95)), 2),
        ttft_p99_ms=round(float(np.percentile(ttfts, 99)), 2),
        tpot_p50_ms=round(float(np.percentile(tpots, 50)), 2),
        tpot_p95_ms=round(float(np.percentile(tpots, 95)), 2),
        itl_p50_ms=round(float(np.percentile(itls, 50)), 2),
        itl_p95_ms=round(float(np.percentile(itls, 95)), 2),
        e2e_p50_ms=round(float(np.percentile(e2es, 50)), 2),
        e2e_p95_ms=round(float(np.percentile(e2es, 95)), 2),
        e2e_p99_ms=round(float(np.percentile(e2es, 99)), 2),
    )
