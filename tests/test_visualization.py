"""Unit tests for visualization and Markdown report generation."""

import json
from pathlib import Path

from llm_opt.visualization import generate_all_charts, generate_markdown_report


def test_generate_charts_and_report(tmp_path: Path):
    sample_results = [
        {
            "target_name": "hf-0.5b-fp16",
            "engine": "hf",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "quantization": "fp16",
            "dtype": "float16",
            "gpu_name": "Test GPU",
            "compute_capability": "8.6",
            "status": "ok",
            "single_stream_latency": {
                "concurrency": 1,
                "num_requests": 4,
                "ttft_p50_ms": 25.0,
                "ttft_p95_ms": 30.0,
                "ttft_p99_ms": 32.0,
                "tpot_p50_ms": 12.0,
                "tpot_p95_ms": 14.0,
                "itl_p50_ms": 12.0,
                "itl_p95_ms": 14.0,
                "e2e_p50_ms": 1500.0,
                "e2e_p95_ms": 1600.0,
                "e2e_p99_ms": 1650.0,
            },
            "throughput_sweep": [
                {"concurrency": 1, "total_requests": 4, "total_prompt_tokens": 256, "total_output_tokens": 512, "wall_time_s": 6.0, "output_tokens_per_sec": 85.3, "total_tokens_per_sec": 128.0, "requests_per_sec": 0.67},
                {"concurrency": 4, "total_requests": 4, "total_prompt_tokens": 256, "total_output_tokens": 512, "wall_time_s": 2.5, "output_tokens_per_sec": 204.8, "total_tokens_per_sec": 307.2, "requests_per_sec": 1.6},
            ],
            "memory": {
                "model_load_vram_mb": 1020.0,
                "peak_vram_mb": 1240.0,
                "device_total_vram_mb": 4096.0,
                "nvml_peak_used_mb": 1400.0,
            },
            "accuracy": {
                "wikitext2_perplexity": 13.4,
                "gsm8k_accuracy": 36.0,
                "gsm8k_correct": 9,
                "gsm8k_total": 25,
                "mmlu_accuracy": None,
            },
        },
        {
            "target_name": "vllm-0.5b-awq",
            "engine": "vllm",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct-AWQ",
            "quantization": "awq",
            "dtype": "float16",
            "gpu_name": "Test GPU",
            "compute_capability": "8.6",
            "status": "ok",
            "single_stream_latency": {
                "concurrency": 1,
                "num_requests": 4,
                "ttft_p50_ms": 14.0,
                "ttft_p95_ms": 18.0,
                "ttft_p99_ms": 19.0,
                "tpot_p50_ms": 5.2,
                "tpot_p95_ms": 6.1,
                "itl_p50_ms": 5.2,
                "itl_p95_ms": 6.1,
                "e2e_p50_ms": 680.0,
                "e2e_p95_ms": 740.0,
                "e2e_p99_ms": 760.0,
            },
            "throughput_sweep": [
                {"concurrency": 1, "total_requests": 4, "total_prompt_tokens": 256, "total_output_tokens": 512, "wall_time_s": 2.7, "output_tokens_per_sec": 189.6, "total_tokens_per_sec": 284.4, "requests_per_sec": 1.48},
                {"concurrency": 4, "total_requests": 4, "total_prompt_tokens": 256, "total_output_tokens": 512, "wall_time_s": 0.9, "output_tokens_per_sec": 568.9, "total_tokens_per_sec": 853.3, "requests_per_sec": 4.44},
            ],
            "memory": {
                "model_load_vram_mb": 480.0,
                "peak_vram_mb": 2600.0,
                "device_total_vram_mb": 4096.0,
                "nvml_peak_used_mb": 2800.0,
            },
            "accuracy": {
                "wikitext2_perplexity": 14.1,
                "gsm8k_accuracy": 32.0,
                "gsm8k_correct": 8,
                "gsm8k_total": 25,
                "mmlu_accuracy": None,
            },
        },
    ]
    res_json = tmp_path / "benchmark_results.json"
    res_json.write_text(json.dumps(sample_results), encoding="utf-8")

    charts_dir = tmp_path / "charts"
    charts = generate_all_charts(res_json, charts_dir)
    assert len(charts) == 5
    for p in charts:
        assert p.exists() and p.stat().st_size > 0

    report_path = generate_markdown_report(res_json, tmp_path / "REPORT.md", charts_dir)
    text = report_path.read_text(encoding="utf-8")
    assert "hf-0.5b-fp16" in text
    assert "vllm-0.5b-awq" in text
    assert "TTFT P95 (ms)" in text
    assert "TPOT P95 (ms)" in text
    assert "Concurrency Scaling Breakdown" in text
