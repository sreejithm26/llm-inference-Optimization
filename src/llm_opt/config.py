"""Configuration schemas and YAML loader for benchmark suites."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class WorkloadConfig:
    """Prompt/generation workload parameters."""

    prompt_tokens: int = 128
    max_new_tokens: int = 128
    warmup_requests: int = 2
    latency_requests: int = 10
    concurrency_levels: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    requests_per_concurrency: int = 16
    temperature: float = 0.0
    seed: int = 42


@dataclass(frozen=True)
class EvalConfig:
    """Accuracy and perplexity evaluation parameters."""

    run_perplexity: bool = True
    wikitext_max_samples: int = 40
    wikitext_stride: int = 256
    wikitext_max_length: int = 512
    run_gsm8k: bool = True
    gsm8k_samples: int = 30
    run_mmlu: bool = False
    mmlu_samples: int = 40


@dataclass(frozen=True)
class RunTarget:
    """Single (engine, model, quantization) benchmark configuration."""

    name: str
    engine: str  # "hf", "vllm", "trtllm"
    model_id: str
    quantization: str  # "fp16", "bf16", "int8", "int4_nf4", "awq", "gptq", "fp8", "int8_sq"
    dtype: str = "float16"
    max_model_len: int = 1024
    gpu_memory_utilization: float = 0.80
    enforce_eager: bool = False
    python_bin: str | None = None
    engine_dir: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkSuiteConfig:
    """Top-level benchmark suite specification."""

    suite_name: str
    hardware_profile: str
    output_dir: str = "results"
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    targets: list[RunTarget] = field(default_factory=list)


def load_suite_config(path: str | Path) -> BenchmarkSuiteConfig:
    """Load a BenchmarkSuiteConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    workload_raw = raw.get("workload", {})
    eval_raw = raw.get("eval", {})
    targets = [RunTarget(**t) for t in raw.get("targets", [])]
    return BenchmarkSuiteConfig(
        suite_name=raw["suite_name"],
        hardware_profile=raw.get("hardware_profile", "unknown"),
        output_dir=raw.get("output_dir", "results"),
        workload=WorkloadConfig(**workload_raw),
        eval=EvalConfig(**eval_raw),
        targets=targets,
    )
