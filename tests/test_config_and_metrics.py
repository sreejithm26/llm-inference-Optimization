"""Unit tests for config loading, workload generation, and latency aggregation."""

from pathlib import Path

from llm_opt.config import load_suite_config
from llm_opt.memory import get_environment_metadata
from llm_opt.metrics import RequestSample, summarize_latency
from llm_opt.workloads import build_prompt_pool


def test_load_local_suite_config():
    cfg = load_suite_config(Path("configs/local_rtx3050.yaml"))
    assert cfg.suite_name == "qwen2.5-local-rtx3050"
    assert len(cfg.targets) >= 5
    assert cfg.workload.concurrency_levels == [1, 2, 4, 8]


def test_build_prompt_pool_deterministic():
    p1 = build_prompt_pool(num_prompts=4, target_tokens=64, seed=42)
    p2 = build_prompt_pool(num_prompts=4, target_tokens=64, seed=42)
    assert p1 == p2
    assert len(p1) == 4
    assert all(len(p) >= 200 for p in p1)


def test_summarize_latency_percentiles():
    samples = [
        RequestSample(prompt_tokens=64, output_tokens=11, ttft_ms=20.0, e2e_latency_ms=120.0, itl_ms_list=[10.0] * 10),
        RequestSample(prompt_tokens=64, output_tokens=11, ttft_ms=40.0, e2e_latency_ms=240.0, itl_ms_list=[20.0] * 10),
    ]
    summary = summarize_latency(samples, concurrency=1)
    assert summary.ttft_p50_ms == 30.0
    assert summary.tpot_p50_ms == 15.0
    assert summary.itl_p50_ms == 15.0
    assert summary.e2e_p50_ms == 180.0


def test_get_environment_metadata_fields():
    env = get_environment_metadata()
    assert "python_version" in env
    assert "gpu_name" in env
    assert "compute_capability" in env
    assert "packages" in env and isinstance(env["packages"], dict)
