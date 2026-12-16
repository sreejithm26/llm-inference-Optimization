# LLM Inference Optimization & Quantization Benchmark Report

**Measured Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU`

## 1. Summary Comparison Table

| Target | Engine | Quant | TTFT P50 (ms) | TPOT P50 (ms) | Peak Out (tok/s) | Peak Concurrency | Model Load (MiB) | Peak VRAM (MiB) | WikiText-2 PPL | GSM8K (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hf-0.5b-fp16 | hf | fp16 | 53.62 | 51.43 | 39.01 | 8 | 1288.5 | 1336.5 | 19.60 | 25.0% |
| hf-0.5b-int8-bnb | hf | int8 | 254.93 | 196.47 | 20.13 | 8 | 726.5 | 792.5 | 19.56 | 25.0% |
| hf-0.5b-int4-nf4 | hf | int4_nf4 | 100.49 | 85.33 | 46.47 | 8 | 704.5 | 752.5 | 21.61 | 25.0% |
| vllm-0.5b-fp16 | vllm | fp16 | 16.50 | 17.50 | 86.87 | 8 | 3324.5 | 3324.5 | 19.60 | 30.0% |
| vllm-0.5b-awq | vllm | awq | 70.28 | 64.68 | 43.94 | 8 | 3396.5 | 3396.5 | 23.29 | 5.0% |
| vllm-0.5b-gptq-int4 | vllm | gptq | 18.65 | 10.19 | 112.30 | 8 | 3408.5 | 3408.5 | 22.66 | 10.0% |
| vllm-0.5b-gptq-int8 | vllm | gptq | 119.60 | 33.67 | 108.20 | 8 | 3440.5 | 3440.5 | 19.59 | 30.0% |
| hf-1.5b-int4-nf4 | hf | int4_nf4 | 113.54 | 79.71 | 25.38 | 8 | 1236.5 | 1340.5 | 14.11 | 10.0% |
| vllm-1.5b-awq | vllm | awq | 354.13 | 329.99 | 14.48 | 8 | 3540.5 | 3547.4 | 14.21 | 15.0% |

## 2. Skipped / Unsupported Targets

- **vllm-0.5b-fp8** (`vllm` / `fp8`): `skipped` — FP8 requires SM >= 8.9 (Ada/Hopper); local GPU is NVIDIA GeForce RTX 3050 Laptop GPU (SM 8.6).

## 3. Tradeoff Visualizations

### 01 Latency Ttft Tpot
![01_latency_ttft_tpot](charts/01_latency_ttft_tpot.png)

### 02 Throughput Vs Concurrency
![02_throughput_vs_concurrency](charts/02_throughput_vs_concurrency.png)

### 03 Memory Footprint
![03_memory_footprint](charts/03_memory_footprint.png)

### 04 Accuracy Tradeoff Pareto
![04_accuracy_tradeoff_pareto](charts/04_accuracy_tradeoff_pareto.png)

### 05 Speedup Over Baseline
![05_speedup_over_baseline](charts/05_speedup_over_baseline.png)
