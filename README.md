# LLM Inference Optimization & Quantization Benchmark

End-to-end benchmarking and quantization pipeline for open-weight LLMs (**Qwen2.5**, **Llama**, **Mistral**) measuring **TTFT**, **TPOT / ITL**, **concurrent throughput**, **GPU memory footprint**, and **quality preservation** (WikiText-2 Perplexity & GSM8K) across **Hugging Face Transformers**, **vLLM**, and a **TensorRT-LLM** backend adapter.

---

## Execution & Verification Status

To keep experimental claims strictly verifiable, this repository separates **locally executed, committed benchmarks** from **unexecuted cloud/Docker configurations**:

| Component | Status | Hardware / Environment | Artifacts |
|---|---|---|---|
| **HF Transformers** (`FP16`, `BnB INT8`, `BnB INT4-NF4`) | **Executed & Committed** | RTX 3050 Laptop (4 GB, SM 8.6), WSL2 | [`results/local_rtx3050/`](results/local_rtx3050) |
| **vLLM** (`FP16`, `AWQ`, `GPTQ-Int4`, `GPTQ-Int8`) | **Executed & Committed** | RTX 3050 Laptop (4 GB, SM 8.6), WSL2 | [`results/local_rtx3050/`](results/local_rtx3050) |
| **Hardware FP8 Guard** (`vllm-0.5b-fp8`) | **Verified Auto-Skip** | SM 8.6 < SM 8.9 (`Ada/Hopper` required) | [`benchmark_results.json`](results/local_rtx3050/benchmark_results.json#L1271-L1287) |
| **TensorRT-LLM Backend** (`FP16`, `FP8`, `W8A8-SQ`, `AWQ`, `GPTQ`) | **Implemented (Not Run Locally)** | Requires Linux TRT-LLM container / datacenter GPU | [`trtllm_backend.py`](src/llm_opt/backends/trtllm_backend.py), [`Dockerfile.trtllm`](docker/Dockerfile.trtllm) |
| **Cloud 7B Suite** (`L4`, `A100`, `H100`) | **Config & Docker Ready (Not Run)** | No L4/A100/H100 results claimed or committed | [`cloud_l4_a100_h100.yaml`](configs/cloud_l4_a100_h100.yaml) |
| **Unit Test Suite** (`7` tests: config, metrics, extract, plots) | **Passing (`7 passed`)** | Verified via `pytest` in WSL venv | [`tests/`](tests) |

---

## Measured Results — Local RTX 3050 Laptop (4 GB VRAM, SM 8.6)

All numbers below come directly from the committed run in [`results/local_rtx3050/benchmark_results.json`](results/local_rtx3050/benchmark_results.json) and [`results/local_rtx3050/benchmark_summary.csv`](results/local_rtx3050/benchmark_summary.csv) on `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` (`prompt_tokens=128` heuristic / ~93 actual tokens, `max_new_tokens=128`, `temperature=0.0`).

### Single-Stream Latency (TTFT vs. TPOT), Throughput, Memory & Accuracy

| Target | Engine | Quant | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms/tok) | Out tok/s (`c=1` → Peak `c=8`) | Speedup vs HF FP16 (TP / TPOT) | Load / Peak VRAM (MiB) | WikiText-2 PPL | GSM8K (`n=20`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hf-0.5b-fp16` | `hf` | `fp16` | 53.62 / 72.23 | 51.43 / 68.52 | 13.62 → **39.01** | 1.00x / 1.00x | 1288.5 / 1336.5 | 19.60 | 25.0% (5/20) |
| `hf-0.5b-int8-bnb` | `hf` | `int8` | 254.93 / 301.20 | 196.47 / 219.96 | 4.74 → **20.13** | 0.52x / 0.26x | 726.5 / 792.5 | 19.56 | 25.0% (5/20) |
| `hf-0.5b-int4-nf4` | `hf` | `int4_nf4` | 100.49 / 187.65 | 85.33 / 98.08 | 11.32 → **46.47** | 1.19x / 0.60x | 704.5 / 752.5 | 21.61 | 25.0% (5/20) |
| `vllm-0.5b-fp16` | `vllm` | `fp16` | **16.50** / 34.96 | 17.50 / 23.88 | 35.06 → **86.87** | 2.23x / 2.94x | 3324.5 / 3324.5 | 19.60 | **30.0%** (6/20) |
| `vllm-0.5b-awq` | `vllm` | `awq` | 70.28 / 117.78 | 64.68 / 101.81 | 8.86 → **43.94** | 1.13x / 0.80x | 3396.5 / 3396.5 | 23.29 | 5.0% (1/20) |
| `vllm-0.5b-gptq-int4` | `vllm` | `gptq` | 18.65 / **19.72** | **10.19** / **10.46** | **46.52** → **112.30** | **2.88x / 5.05x** | 3408.5 / 3408.5 | 22.66 | 10.0% (2/20) |
| `vllm-0.5b-gptq-int8` | `vllm` | `gptq` | 119.60 / 120.82 | 33.67 / 34.22 | 28.39 → **108.20** | 2.77x / 1.53x | 3440.5 / 3440.5 | **19.59** | **30.0%** (6/20) |
| `hf-1.5b-int4-nf4` | `hf` | `int4_nf4` | 113.54 / 135.57 | 79.71 / 85.90 | 9.71 → **25.38** | 0.65x / 0.65x | 1236.5 / 1340.5 | **14.11** | 10.0% (2/20) |
| `vllm-1.5b-awq` | `vllm` | `awq` | 354.13 / 381.70 | 329.99 / 338.41 | 2.96 → **14.48** | 0.37x / 0.16x | 3540.5 / 3547.4 | 14.21 | 15.0% (3/20) |
| `vllm-0.5b-fp8` | `vllm` | `fp8` | *skipped* | *skipped* | *skipped* | — | — | — | — |

> **Key Measured Findings:**
> - **Best overall speed-vs-quality balance (`0.5B`):** `vllm-0.5b-gptq-int8` achieved **108.20 tok/s** (`2.77x` HF FP16 throughput) with **zero perplexity degradation** (`19.59` vs `19.60`) and matched top GSM8K accuracy (`30.0%`).
> - **Peak raw throughput & decode speed (`0.5B`):** `vllm-0.5b-gptq-int4` reached **112.30 tok/s** at `c=8` (`2.88x` HF FP16) and **10.19 ms/tok TPOT P50** (`5.05x` faster single-stream decode than HF FP16), at the cost of higher WikiText-2 PPL (`22.66` vs `19.60`) and lower small-sample GSM8K (`10.0%`).
> - **Not all quantization improves speed:** `hf-0.5b-int8-bnb` (`LLM.int8()` mixed-precision decomposition) was **slower** than `hf-0.5b-fp16` (`196.47` vs `51.43 ms/tok` TPOT) despite halving VRAM (`792.5` vs `1336.5 MiB`), because dequantization overhead dominates small models on Ampere. Similarly, `vllm-0.5b-awq` and `vllm-1.5b-awq` underperformed GPTQ on this 4 GB GPU (`64.68` and `329.99 ms/tok` TPOT).
> - **Why vLLM VRAM shows ~3.3–3.5 GiB:** vLLM pre-allocates its PagedAttention KV-cache pool up front according to `gpu_memory_utilization` (`0.68`–`0.70` of 4095.5 MiB), whereas Hugging Face allocates weights + activations dynamically (`752.5`–`1340.5 MiB`).

---

## Concurrency Scaling: Throughput vs. Latency

Autoregressive LLM decoding at concurrency `c=1` is **memory-bandwidth bound**—every generated token streams model weights from VRAM into compute units for a single sequence. Increasing concurrency batches multiple active requests together, amortizing weight reads across requests and driving up aggregate token throughput, while introducing queueing/step contention that raises per-request **TTFT** and **TPOT**.

Measured concurrency sweep on `Qwen2.5-0.5B-Instruct` (`10` requests per level, `max_new_tokens=128`):

| Target | Metric | `c=1` | `c=2` | `c=4` | `c=8` | Scaling (`c=1` → `c=8`) |
|---|---|---:|---:|---:|---:|---:|
| `hf-0.5b-fp16` | Out tok/s / Req/s | 13.62 / 0.106 | 14.82 / 0.116 | 29.09 / 0.227 | 39.01 / 0.305 | **2.86x** throughput |
| `hf-0.5b-int4-nf4` | Out tok/s / Req/s | 11.32 / 0.088 | 22.02 / 0.172 | 33.19 / 0.259 | 46.47 / 0.363 | **4.11x** throughput |
| `vllm-0.5b-fp16` | Out tok/s / Req/s | 35.06 / 0.274 | 25.29 / 0.198 | 41.74 / 0.326 | 86.87 / 0.679 | **2.48x** throughput |
| `vllm-0.5b-fp16` | TTFT P50 / TPOT P50 (ms) | 21.24 / 21.88 | 132.14 / 78.46 | 135.40 / 80.32 | 140.32 / 79.54 | TTFT **6.6x**, TPOT **3.6x** |
| `vllm-0.5b-gptq-int4` | Out tok/s / Req/s | 46.52 / 0.363 | 55.94 / 0.437 | 94.14 / 0.735 | **112.30 / 0.877** | **2.41x** throughput |
| `vllm-0.5b-gptq-int4` | TTFT P50 / TPOT P50 (ms) | 32.08 / 25.21 | 68.43 / 35.20 | 69.49 / 34.44 | 147.68 / 46.12 | TTFT **4.6x**, TPOT **1.8x** |
| `vllm-0.5b-gptq-int8` | Out tok/s / Req/s | 28.39 / 0.222 | 51.93 / 0.406 | 78.29 / 0.612 | **108.20 / 0.845** | **3.81x** throughput |
| `vllm-0.5b-gptq-int8` | TTFT P50 / TPOT P50 (ms) | 83.58 / 34.06 | 88.84 / 37.20 | 98.29 / 40.50 | 171.21 / 44.10 | TTFT **2.0x**, TPOT **1.3x** |

*Observation:* Under vLLM continuous batching, `vllm-0.5b-gptq-int8` scales smoothly (`28.39 → 108.20 tok/s`) with modest TPOT increase (`34.06 → 44.10 ms/tok`), while `vllm-0.5b-fp16` exhibits a `c=2` latency jump (`21.88 → 78.46 ms/tok` TPOT) before throughput recovers at `c=8` (`86.87 tok/s`).

---

## Generated Tradeoff Charts & Example Output

All 5 charts below were generated automatically from [`results/local_rtx3050/benchmark_results.json`](results/local_rtx3050/benchmark_results.json) via `llm-opt-bench plot`:

### 1. Single-Stream TTFT vs. TPOT (`P50` & `P95`)
![Latency TTFT and TPOT](results/local_rtx3050/charts/01_latency_ttft_tpot.png)

### 2. Output & Request Throughput vs. Concurrency
![Throughput vs Concurrency](results/local_rtx3050/charts/02_throughput_vs_concurrency.png)

### 3. GPU Memory Footprint (Model Load vs. Peak Inference VRAM)
![Memory Footprint](results/local_rtx3050/charts/03_memory_footprint.png)

### 4. Throughput vs. Perplexity & GSM8K Pareto Tradeoffs
![Accuracy Tradeoff Pareto](results/local_rtx3050/charts/04_accuracy_tradeoff_pareto.png)

### 5. End-to-End Speedup Relative to `hf-0.5b-fp16`
![Speedup Over Baseline](results/local_rtx3050/charts/05_speedup_over_baseline.png)

### Example Artifact Output (`benchmark_results.json` & `benchmark_summary.csv`)

<details>
<summary>Sample JSON record (<code>vllm-0.5b-gptq-int4</code>) and CSV summary output</summary>

```json
{
  "target_name": "vllm-0.5b-gptq-int4",
  "engine": "vllm",
  "model_id": "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
  "quantization": "gptq",
  "dtype": "float16",
  "gpu_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
  "compute_capability": "8.6",
  "status": "ok",
  "single_stream_latency": {
    "concurrency": 1,
    "num_requests": 8,
    "ttft_p50_ms": 18.65,
    "ttft_p95_ms": 19.72,
    "tpot_p50_ms": 10.19,
    "tpot_p95_ms": 10.46,
    "itl_p50_ms": 9.42,
    "e2e_p50_ms": 1310.52
  },
  "memory": {
    "model_load_vram_mb": 3408.5,
    "peak_vram_mb": 3408.5,
    "device_total_vram_mb": 4095.5,
    "nvml_peak_used_mb": 3540.5
  },
  "accuracy": {
    "wikitext2_perplexity": 22.6628,
    "gsm8k_accuracy": 10.0,
    "gsm8k_correct": 2,
    "gsm8k_total": 20
  }
}
```

See the full generated report at [`results/local_rtx3050/REPORT.md`](results/local_rtx3050/REPORT.md) and CSV at [`results/local_rtx3050/benchmark_summary.csv`](results/local_rtx3050/benchmark_summary.csv).

</details>

---

## Hardware, Software Stack & Workload Profiles

### Measured Local Environment
| Parameter | Value |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop GPU` (4,096 MiB / 4,095.5 MiB VRAM, Ampere `SM 8.6`) |
| **OS / Host** | WSL2 Ubuntu on Windows |
| **NVIDIA Driver / CUDA** | Driver `566.07`, CUDA `12.6` (`torch 2.7.0+cu126`) |
| **Python & Frameworks** | Python `3.12.16`, `transformers 4.52.4`, `vllm 0.9.2`, `bitsandbytes 0.51.0`, `datasets 5.0.1`, `nvidia-ml-py 13.620.70` |

### Local vs. Cloud Workload Configurations

| Setting | Local Suite (`configs/local_rtx3050.yaml`) | Cloud Suite (`configs/cloud_l4_a100_h100.yaml`) |
|---|---|---|
| **Status** | **Executed & Committed** | **Ready to Run (Not Yet Executed)** |
| **Target Hardware** | 4 GB Ampere (`SM 8.6`) | L4 (24 GB, `SM 8.9`), A100 (`SM 8.0`), H100 (`SM 9.0`) |
| **Models** | `Qwen2.5-0.5B-Instruct`, `Qwen2.5-1.5B-Instruct` | `Qwen2.5-7B-Instruct` |
| **Engines** | HF Transformers, vLLM | HF Transformers, vLLM, TensorRT-LLM |
| **Prompt / Decode** | `prompt_tokens: 128` (~93 tok actual), `max_new_tokens: 128` | `prompt_tokens: 256`, `max_new_tokens: 256` |
| **Warmup / Latency** | `warmup: 2`, `latency_requests: 8` | `warmup: 3`, `latency_requests: 20` |
| **Concurrency Sweep** | `[1, 2, 4, 8]`, `10` req/level | `[1, 4, 8, 16, 32]`, `32` req/level |
| **Evaluations** | WikiText-2 (`30` samples), GSM8K (`20` samples) | WikiText-2 (`80`), GSM8K (`100`), MMLU (`100`) |

---

## Benchmark Methodology & Limitations

1. **Subprocess Isolation ([`runner.py`](src/llm_opt/benchmark/runner.py)):** Each `(engine, model, quantization)` target runs in a fresh Python subprocess via `llm-opt-bench run-single` and saves incrementally to JSON/CSV. This eliminates PyTorch/vLLM CUDA caching-allocator carryover and cross-library conflicts.
2. **Backend Concurrency Semantics ([`hf_backend.py`](src/llm_opt/backends/hf_backend.py) vs [`vllm_backend.py`](src/llm_opt/backends/vllm_backend.py)):**
   - **Single-stream (`c=1`):** Both backends use token streaming (`TextIteratorStreamer` for HF, `AsyncLLMEngine.generate` async iterator for vLLM) for true TTFT, TPOT, and ITL measurements.
   - **Concurrent sweep (`c > 1`):** vLLM uses `AsyncLLMEngine` bounded by `asyncio.Semaphore(concurrency)` (continuous batching with true per-request streaming TTFT/ITL). Vanilla HF uses static left-padded `model.generate()` batches of size `concurrency` (requests wait until the slowest sequence in the batch finishes); because batched `model.generate()` does not emit per-token callbacks, `hf_backend.run_concurrent()` approximates `ttft_ms = batch_ms / output_tokens` (making concurrent `ttft_p50 == tpot_p50` for HF entries—use `single_stream_latency` for HF TTFT).
3. **Memory Measurement Semantics ([`memory.py`](src/llm_opt/memory.py)):** Reports both `torch.cuda.max_memory_allocated()` and background `NVML` polling (`50 ms` interval, delta above pre-load baseline). Because vLLM pre-allocates its KV-cache pool (`gpu_memory_utilization: 0.68`–`0.70`), its reported `model_load_vram_mb` reflects reserved engine capacity rather than bare weight size.
4. **Prompt Tokenization Heuristic ([`workloads.py`](src/llm_opt/workloads.py)):** Deterministic prompts are padded to `target_tokens * 4` characters (`512` chars for `prompt_tokens: 128`), which tokenizes to `~93–94` tokens with the Qwen2.5 tokenizer (`932–938` prompt tokens per 10-request sweep). All engines receive the exact same prompts (`seed=42`).
5. **Evaluation Sample Size & Statistical Variance:** Local evaluation uses `30` WikiText-2 text chunks and `20` GSM8K problems for fast turnaround on a 4 GB laptop GPU. At `n=20`, each question shifts GSM8K accuracy by `5.0` percentage points, so small differences on `0.5B`/`1.5B` models reflect finite-sample noise alongside quantization effects.
6. **Pre-Quantized Checkpoints vs. Calibration:** Local benchmarks compare official Hugging Face `AWQ` / `GPTQ` checkpoints against `bitsandbytes` dynamic quantization; calibration helpers in [`src/llm_opt/quantization/`](src/llm_opt/quantization) are provided separately via `llm-opt-bench quantize`.

---

## Implementation vs. Integration Breakdown

| Built in This Repository | Wraps Upstream Libraries |
|---|---|
| Unified [`InferenceBackend`](src/llm_opt/backends/base.py) abstraction (`load`, `unload`, `generate_stream`, `run_concurrent`, `generate_batch_texts`, `compute_text_nll`) | Model weights & execution kernels: `transformers`, `bitsandbytes`, `vllm`, `tensorrt_llm` |
| Subprocess-isolated benchmark orchestrator & incremental CSV/JSON persistence ([`runner.py`](src/llm_opt/benchmark/runner.py)) | Quantization calibrators: `autoawq`, `gptqmodel`, `llmcompressor` |
| Streaming TTFT/TPOT/ITL percentile profiler ([`metrics.py`](src/llm_opt/metrics.py), [`latency.py`](src/llm_opt/benchmark/latency.py), [`throughput.py`](src/llm_opt/benchmark/throughput.py)) | Dataset loaders: `datasets` (`wikitext-2-raw-v1`, `openai/gsm8k`, `cais/mmlu`) |
| `SM >= 8.9` FP8 hardware guard & PyTorch + NVML peak memory sampler ([`memory.py`](src/llm_opt/memory.py)) | Plotting primitives: `matplotlib`, `seaborn`, `pandas` |
| Sliding-window perplexity, GSM8K regex extractor, MMLU evaluator ([`eval/`](src/llm_opt/eval)) | Container base images: `vllm/vllm-openai`, `nvcr.io/nvidia/tensorrt-llm/release` |
| Automated 5-chart generator & Markdown report builder ([`visualization/`](src/llm_opt/visualization)) | — |

---

## Repository Structure

```text
├── configs/
│   ├── local_rtx3050.yaml          # Executed 4 GB local suite (Qwen2.5-0.5B / 1.5B)
│   └── cloud_l4_a100_h100.yaml     # Cloud 7B suite (HF + vLLM + TensorRT-LLM)
├── docker/
│   ├── Dockerfile.vllm             # vLLM + HF cloud runner image
│   ├── Dockerfile.trtllm           # TensorRT-LLM cloud runner image
│   └── docker-compose.yml          # GPU compose definitions
├── results/local_rtx3050/          # Committed local benchmark artifacts
│   ├── benchmark_results.json      # Raw per-target metrics & sweeps
│   ├── benchmark_summary.csv       # Flattened comparison table
│   ├── REPORT.md                   # Auto-generated report
│   └── charts/                     # 5 generated PNG tradeoff plots
├── scripts/
│   ├── run_local_suite.sh          # WSL2 local suite entrypoint
│   └── run_cloud_suite.sh          # Cloud suite entrypoint
├── src/llm_opt/                    # Core Python package (`llm-opt-bench` CLI)
└── tests/                          # Unit tests (config, metrics, GSM8K extract, plots)
```

---

## Quickstart & Reproducibility

### 1. Reproduce Local Charts & Report from Committed JSON
```bash
pip install -e ".[dev]"
llm-opt-bench plot \
  --results results/local_rtx3050/benchmark_results.json \
  --charts-dir results/local_rtx3050/charts \
  --report results/local_rtx3050/REPORT.md
```

### 2. Run Local WSL2 Benchmark Suite
```bash
pip install -e ".[hf,vllm,dev]"
bash scripts/run_local_suite.sh configs/local_rtx3050.yaml
```

### 3. Run Cloud Docker Suite (L4 / A100 / H100 — Unverified Here)
```bash
docker compose -f docker/docker-compose.yml run --rm bench-vllm
docker compose -f docker/docker-compose.yml run --rm bench-trtllm
```

### 4. Run Unit Tests
```bash
pytest
```
