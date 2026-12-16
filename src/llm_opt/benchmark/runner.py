"""Benchmark suite orchestrator, isolated-env runner, and result persistence."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from rich.console import Console

from llm_opt.backends import create_backend
from llm_opt.benchmark.latency import run_latency_benchmark
from llm_opt.benchmark.throughput import run_throughput_sweep
from llm_opt.config import BenchmarkSuiteConfig, RunTarget
from llm_opt.eval import evaluate_gsm8k, evaluate_mmlu, evaluate_wikitext2_perplexity
from llm_opt.memory import (
    NvmlPeakMonitor,
    get_environment_metadata,
    get_gpu_info,
    get_torch_peak_vram_mb,
)
from llm_opt.metrics import AccuracySummary, BenchmarkResult, MemorySummary

console = Console()


def run_single_target(
    target: RunTarget,
    suite: BenchmarkSuiteConfig,
) -> BenchmarkResult:
    """Execute latency, throughput, memory, and accuracy benchmarks for one target."""
    gpu = get_gpu_info()
    if target.quantization.lower() == "fp8" and not gpu.supports_fp8:
        return BenchmarkResult(
            target_name=target.name,
            engine=target.engine,
            model_id=target.model_id,
            quantization=target.quantization,
            dtype=target.dtype,
            gpu_name=gpu.name,
            compute_capability=gpu.compute_capability,
            status="skipped",
            error_message=(
                f"FP8 requires SM >= 8.9 (Ada/Hopper); local GPU is {gpu.name} (SM {gpu.compute_capability})."
            ),
        )

    backend = create_backend(target)
    try:
        with NvmlPeakMonitor() as nvml_mon:
            backend.load()
            single_latency = run_latency_benchmark(backend, suite.workload)
            throughput_sweep, latency_by_conc = run_throughput_sweep(backend, suite.workload)

            torch_peak = get_torch_peak_vram_mb()
            nvml_delta_peak = max(0.0, nvml_mon.peak_mb - nvml_mon.baseline_mb)
            memory = MemorySummary(
                model_load_vram_mb=backend.model_load_vram_mb,
                peak_vram_mb=round(max(torch_peak, nvml_delta_peak), 2),
                device_total_vram_mb=gpu.total_vram_mb,
                nvml_peak_used_mb=round(nvml_mon.peak_mb, 2),
            )

            ppl: float | None = None
            if suite.eval.run_perplexity:
                ppl = evaluate_wikitext2_perplexity(
                    backend=backend,
                    model_id=target.model_id,
                    max_samples=suite.eval.wikitext_max_samples,
                    max_length=suite.eval.wikitext_max_length,
                    stride=suite.eval.wikitext_stride,
                )

            gsm_acc: float | None = None
            gsm_correct: int | None = None
            gsm_total: int | None = None
            if suite.eval.run_gsm8k:
                gsm_acc, gsm_correct, gsm_total = evaluate_gsm8k(
                    backend=backend,
                    num_samples=suite.eval.gsm8k_samples,
                )

            mmlu_acc: float | None = None
            if suite.eval.run_mmlu:
                mmlu_acc = evaluate_mmlu(
                    backend=backend,
                    num_samples=suite.eval.mmlu_samples,
                )

        return BenchmarkResult(
            target_name=target.name,
            engine=target.engine,
            model_id=target.model_id,
            quantization=target.quantization,
            dtype=target.dtype,
            gpu_name=gpu.name,
            compute_capability=gpu.compute_capability,
            status="ok",
            single_stream_latency=single_latency,
            throughput_sweep=throughput_sweep,
            latency_by_concurrency=latency_by_conc,
            memory=memory,
            accuracy=AccuracySummary(
                wikitext2_perplexity=ppl,
                gsm8k_accuracy=gsm_acc,
                gsm8k_correct=gsm_correct,
                gsm8k_total=gsm_total,
                mmlu_accuracy=mmlu_acc,
            ),
            metadata={
                "hardware_profile": suite.hardware_profile,
                "environment": get_environment_metadata(),
                "workload": asdict(suite.workload),
            },
        )
    except Exception as exc:
        console.print(f"[red]Target {target.name} failed:[/red] {exc}")
        return BenchmarkResult(
            target_name=target.name,
            engine=target.engine,
            model_id=target.model_id,
            quantization=target.quantization,
            dtype=target.dtype,
            gpu_name=gpu.name,
            compute_capability=gpu.compute_capability,
            status="error",
            error_message=str(exc),
        )
    finally:
        try:
            backend.unload()
        except Exception:
            pass


def _run_target_in_subprocess(
    target: RunTarget,
    suite: BenchmarkSuiteConfig,
) -> dict[str, Any]:
    """Run one target in a dedicated Python executable (isolates CUDA/vLLM/TRT-LLM envs)."""
    py_bin = target.python_bin
    assert py_bin is not None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir) / "single_target.yaml"
        tmp_out = Path(tmpdir) / "single_result.json"
        payload = {
            "suite_name": suite.suite_name,
            "hardware_profile": suite.hardware_profile,
            "output_dir": str(tmpdir),
            "workload": asdict(suite.workload),
            "eval": asdict(suite.eval),
            "targets": [asdict(target)],
        }
        tmp_cfg.write_text(yaml.safe_dump(payload), encoding="utf-8")
        cmd = [
            py_bin,
            "-m",
            "llm_opt.cli",
            "run-single",
            "--config",
            str(tmp_cfg),
            "--out",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if tmp_out.exists():
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        gpu = get_gpu_info()
        return BenchmarkResult(
            target_name=target.name,
            engine=target.engine,
            model_id=target.model_id,
            quantization=target.quantization,
            dtype=target.dtype,
            gpu_name=gpu.name,
            compute_capability=gpu.compute_capability,
            status="error",
            error_message=f"Subprocess failed (exit {proc.returncode}): {proc.stderr[-800:]}",
        ).to_dict()


def results_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten BenchmarkResult dicts into an analysis-ready summary DataFrame."""
    rows: list[dict[str, Any]] = []
    for r in results:
        if r.get("status") != "ok":
            rows.append(
                {
                    "target_name": r["target_name"],
                    "engine": r["engine"],
                    "model_id": r["model_id"],
                    "quantization": r["quantization"],
                    "status": r["status"],
                    "error_message": r.get("error_message"),
                }
            )
            continue

        lat = r.get("single_stream_latency") or {}
        mem = r.get("memory") or {}
        acc = r.get("accuracy") or {}
        sweep = r.get("throughput_sweep") or []
        best_tp = max(sweep, key=lambda x: x["output_tokens_per_sec"], default={})
        c1_tp = next((x for x in sweep if x["concurrency"] == 1), {})

        rows.append(
            {
                "target_name": r["target_name"],
                "engine": r["engine"],
                "model_id": r["model_id"],
                "quantization": r["quantization"],
                "status": "ok",
                "gpu_name": r["gpu_name"],
                "ttft_p50_ms": lat.get("ttft_p50_ms"),
                "ttft_p95_ms": lat.get("ttft_p95_ms"),
                "tpot_p50_ms": lat.get("tpot_p50_ms"),
                "tpot_p95_ms": lat.get("tpot_p95_ms"),
                "itl_p50_ms": lat.get("itl_p50_ms"),
                "e2e_p50_ms": lat.get("e2e_p50_ms"),
                "e2e_p95_ms": lat.get("e2e_p95_ms"),
                "c1_output_tok_s": c1_tp.get("output_tokens_per_sec"),
                "peak_concurrency": best_tp.get("concurrency"),
                "peak_output_tok_s": best_tp.get("output_tokens_per_sec"),
                "peak_req_s": best_tp.get("requests_per_sec"),
                "model_load_vram_mb": mem.get("model_load_vram_mb"),
                "peak_vram_mb": mem.get("peak_vram_mb"),
                "wikitext2_ppl": acc.get("wikitext2_perplexity"),
                "gsm8k_acc_pct": acc.get("gsm8k_accuracy"),
                "mmlu_acc_pct": acc.get("mmlu_accuracy"),
            }
        )
    return pd.DataFrame(rows)


def run_benchmark_suite(suite: BenchmarkSuiteConfig, isolate_subprocesses: bool = True) -> Path:
    """Run all targets in `suite`, save JSON + CSV, and return the output directory."""
    out_dir = Path(suite.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_results: list[dict[str, Any]] = []

    for idx, target in enumerate(suite.targets, start=1):
        console.rule(
            f"[bold cyan][{idx}/{len(suite.targets)}] {target.name} ({target.engine} / {target.quantization})"
        )
        if isolate_subprocesses and target.python_bin:
            result_dict = _run_target_in_subprocess(target, suite)
        elif isolate_subprocesses:
            # Run each target in a fresh python subprocess to guarantee clean CUDA allocator state
            import sys

            patched = RunTarget(
                name=target.name,
                engine=target.engine,
                model_id=target.model_id,
                quantization=target.quantization,
                dtype=target.dtype,
                max_model_len=target.max_model_len,
                gpu_memory_utilization=target.gpu_memory_utilization,
                enforce_eager=target.enforce_eager,
                python_bin=sys.executable,
                engine_dir=target.engine_dir,
                extra=target.extra,
            )
            result_dict = _run_target_in_subprocess(patched, suite)
        else:
            result_dict = run_single_target(target, suite).to_dict()

        raw_results.append(result_dict)
        # Incremental save so partial progress is never lost
        (out_dir / "benchmark_results.json").write_text(
            json.dumps(raw_results, indent=2),
            encoding="utf-8",
        )
        df = results_to_dataframe(raw_results)
        df.to_csv(out_dir / "benchmark_summary.csv", index=False)

    return out_dir
