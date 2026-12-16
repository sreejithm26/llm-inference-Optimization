# LLM Inference Optimization & Quantization Pipeline

End-to-end benchmarking and quantization suite for open LLMs (**Qwen2.5**, **Llama**, **Mistral**) across **Vanilla Hugging Face Transformers**, **vLLM**, and **TensorRT-LLM**, measuring **TTFT**, **TPOT / ITL**, **concurrent throughput**, **peak GPU VRAM**, and **accuracy loss** (WikiText-2 Perplexity & GSM8K).

---

## Architecture

The codebase is broken into small, single-responsibility modules under [`src/llm_opt/`](src/llm_opt):

- [`config.py`](src/llm_opt/config.py) — YAML suite loader and typed target/workload/eval configs.
- [`metrics.py`](src/llm_opt/metrics.py) — Per-request timing samples (`ttft_ms`, `tpot_ms`, `itl_ms_list`, `e2e_latency_ms`) and percentile aggregation.
- [`memory.py`](src/llm_opt/memory.py) — GPU compute-capability detection (`SM >= 8.9` FP8 guard), PyTorch peak CUDA allocator tracking, and background NVML polling.
- [`workloads.py`](src/llm_opt/workloads.py) — Deterministic prompt generation for fair cross-engine comparisons.
- [`backends/`](src/llm_opt/backends) — Unified [`InferenceBackend`](src/llm_opt/backends/base.py) interface:
  - [`hf_backend.py`](src/llm_opt/backends/hf_backend.py) — Vanilla HF Transformers (`FP16`, `BF16`, `bitsandbytes` INT8/INT4-NF4, `AWQ`, `GPTQ`) with `TextIteratorStreamer` for TTFT/ITL and static-batch concurrency.
  - [`vllm_backend.py`](src/llm_opt/backends/vllm_backend.py) — vLLM `AsyncLLMEngine` (PagedAttention + continuous batching + `prompt_logprobs` perplexity).
  - [`trtllm_backend.py`](src/llm_opt/backends/trtllm_backend.py) — TensorRT-LLM (`FP16`, `W8A8_SQ_PER_CHANNEL`, `W4A16_AWQ`, `W4A16_GPTQ`, and `FP8` on Ada/Hopper).
- [`quantization/`](src/llm_opt/quantization) — Calibration exporters for [AWQ](src/llm_opt/quantization/awq_quant.py), [GPTQ](src/llm_opt/quantization/gptq_quant.py), and [FP8 / INT8 SmoothQuant](src/llm_opt/quantization/fp8_int8_quant.py).
- [`eval/`](src/llm_opt/eval) — [WikiText-2 sliding-window perplexity](src/llm_opt/eval/perplexity.py) and [GSM8K / MMLU accuracy](src/llm_opt/eval/accuracy.py).
- [`benchmark/`](src/llm_opt/benchmark) — Single-stream latency, concurrent throughput sweep, and subprocess-isolated orchestrator (prevents CUDA allocator & library conflicts across engines).
- [`visualization/`](src/llm_opt/visualization) — [Matplotlib/Seaborn tradeoff charts](src/llm_opt/visualization/plots.py) and [Markdown report generator](src/llm_opt/visualization/report.py).

---

## Hardware Profiles

### 1. Local Profile (`configs/local_rtx3050.yaml`)
Designed for **4 GB VRAM Ampere GPUs (e.g., RTX 3050 Laptop, SM 8.6)** in WSL2 Ubuntu:
- Uses ungated `Qwen/Qwen2.5-0.5B-Instruct` (FP16, INT8, INT4-NF4, AWQ, GPTQ-Int4, GPTQ-Int8) and `Qwen/Qwen2.5-1.5B-Instruct` (INT4-NF4, AWQ).
- Native FP8 Tensor Cores require Ada Lovelace (`SM 8.9`) or Hopper (`SM 9.0`); FP8 targets are automatically guarded and skipped on `SM < 8.9`.

### 2. Cloud Profile (`configs/cloud_l4_a100_h100.yaml` + `docker/`)
Designed for **NVIDIA L4 (24 GB, SM 8.9)**, **A100 (40/80 GB, SM 8.0)**, and **H100 (80 GB, SM 9.0)**:
- Benchmarks `Qwen/Qwen2.5-7B-Instruct` across HF Transformers, vLLM, and TensorRT-LLM including native **FP8**, **INT8 SmoothQuant (W8A8)**, **INT4 AWQ**, and **GPTQ**.

---

## Quickstart

### Local WSL2 Run
```bash
bash scripts/run_local_suite.sh configs/local_rtx3050.yaml
```

### Cloud Docker Run (vLLM & TensorRT-LLM)
```bash
docker compose -f docker/docker-compose.yml run --rm bench-vllm
docker compose -f docker/docker-compose.yml run --rm bench-trtllm
```

### Re-generate Charts & Report
```bash
llm-opt-bench plot \
  --results results/local_rtx3050/benchmark_results.json \
  --charts-dir results/local_rtx3050/charts \
  --report results/local_rtx3050/REPORT.md
```

### Run Unit Tests
```bash
pytest
```
