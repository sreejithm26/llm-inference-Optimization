# LLM Inference Optimization & Quantization Benchmark Report

**Measured Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`SM 8.6`, `4095.5 MiB` VRAM)
**Hardware Profile:** `RTX-3050-Laptop-4GB-SM86`

## 1. Summary Comparison Table

| Target | Engine | Quant | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | TPOT P95 (ms) | Peak Out (tok/s) | Peak Concurrency | Model Load (MiB) | Peak VRAM (MiB) | WikiText-2 PPL | GSM8K (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hf-0.5b-fp16 | hf | fp16 | 53.62 | 72.23 | 51.43 | 68.52 | 39.01 | 8 | 1288.5 | 1336.5 | 19.60 | 25.0% |
| hf-0.5b-int8-bnb | hf | int8 | 254.93 | 301.20 | 196.47 | 219.96 | 20.13 | 8 | 726.5 | 792.5 | 19.56 | 25.0% |
| hf-0.5b-int4-nf4 | hf | int4_nf4 | 100.49 | 187.65 | 85.33 | 98.08 | 46.47 | 8 | 704.5 | 752.5 | 21.61 | 25.0% |
| vllm-0.5b-fp16 | vllm | fp16 | 16.50 | 34.96 | 17.50 | 23.88 | 86.87 | 8 | 3324.5 | 3324.5 | 19.60 | 30.0% |
| vllm-0.5b-awq | vllm | awq | 70.28 | 117.78 | 64.68 | 101.81 | 43.94 | 8 | 3396.5 | 3396.5 | 23.29 | 5.0% |
| vllm-0.5b-gptq-int4 | vllm | gptq | 18.65 | 19.72 | 10.19 | 10.46 | 112.30 | 8 | 3408.5 | 3408.5 | 22.66 | 10.0% |
| vllm-0.5b-gptq-int8 | vllm | gptq | 119.60 | 120.82 | 33.67 | 34.22 | 108.20 | 8 | 3440.5 | 3440.5 | 19.59 | 30.0% |
| hf-1.5b-int4-nf4 | hf | int4_nf4 | 113.54 | 135.57 | 79.71 | 85.90 | 25.38 | 8 | 1236.5 | 1340.5 | 14.11 | 10.0% |
| vllm-1.5b-awq | vllm | awq | 354.13 | 381.70 | 329.99 | 338.41 | 14.48 | 8 | 3540.5 | 3547.4 | 14.21 | 15.0% |

## 2. Concurrency Scaling Breakdown

| Target | Concurrency | Out (tok/s) | Req/s | TTFT P50 (ms) | TPOT P50 (ms) | E2E P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| hf-0.5b-fp16 | 1 | 13.62 | 0.106 | 63.78 | 63.78 | 8163.30 |
| hf-0.5b-fp16 | 2 | 14.82 | 0.116 | 132.90 | 132.90 | 17010.81 |
| hf-0.5b-fp16 | 4 | 29.09 | 0.227 | 117.73 | 117.73 | 15069.54 |
| hf-0.5b-fp16 | 8 | 39.01 | 0.305 | 132.46 | 132.46 | 16954.54 |
| hf-0.5b-int8-bnb | 1 | 4.74 | 0.037 | 209.35 | 209.35 | 26797.30 |
| hf-0.5b-int8-bnb | 2 | 9.23 | 0.072 | 210.61 | 210.61 | 26957.83 |
| hf-0.5b-int8-bnb | 4 | 14.40 | 0.112 | 238.26 | 238.26 | 30497.26 |
| hf-0.5b-int8-bnb | 8 | 20.13 | 0.157 | 256.95 | 256.95 | 32889.02 |
| hf-0.5b-int4-nf4 | 1 | 11.32 | 0.088 | 88.23 | 88.23 | 11293.68 |
| hf-0.5b-int4-nf4 | 2 | 22.02 | 0.172 | 91.47 | 91.47 | 11708.60 |
| hf-0.5b-int4-nf4 | 4 | 33.19 | 0.259 | 102.58 | 102.58 | 13130.20 |
| hf-0.5b-int4-nf4 | 8 | 46.47 | 0.363 | 117.47 | 117.47 | 15036.69 |
| vllm-0.5b-fp16 | 1 | 35.06 | 0.274 | 21.24 | 21.88 | 2805.69 |
| vllm-0.5b-fp16 | 2 | 25.29 | 0.198 | 132.14 | 78.46 | 10097.62 |
| vllm-0.5b-fp16 | 4 | 41.74 | 0.326 | 135.40 | 80.32 | 10328.32 |
| vllm-0.5b-fp16 | 8 | 86.87 | 0.679 | 140.32 | 79.54 | 10238.81 |
| vllm-0.5b-awq | 1 | 8.86 | 0.069 | 134.87 | 111.00 | 14234.18 |
| vllm-0.5b-awq | 2 | 17.66 | 0.138 | 227.95 | 112.75 | 14536.08 |
| vllm-0.5b-awq | 4 | 30.31 | 0.237 | 222.99 | 109.99 | 14189.66 |
| vllm-0.5b-awq | 8 | 43.94 | 0.343 | 245.49 | 113.27 | 14630.71 |
| vllm-0.5b-gptq-int4 | 1 | 46.52 | 0.363 | 32.08 | 25.21 | 3233.77 |
| vllm-0.5b-gptq-int4 | 2 | 55.94 | 0.437 | 68.43 | 35.20 | 4574.34 |
| vllm-0.5b-gptq-int4 | 4 | 94.14 | 0.735 | 69.49 | 34.44 | 4452.78 |
| vllm-0.5b-gptq-int4 | 8 | 112.30 | 0.877 | 147.68 | 46.12 | 6005.19 |
| vllm-0.5b-gptq-int8 | 1 | 28.39 | 0.222 | 83.58 | 34.06 | 4378.48 |
| vllm-0.5b-gptq-int8 | 2 | 51.93 | 0.406 | 88.84 | 37.20 | 4808.52 |
| vllm-0.5b-gptq-int8 | 4 | 78.29 | 0.612 | 98.29 | 40.50 | 5241.79 |
| vllm-0.5b-gptq-int8 | 8 | 108.20 | 0.845 | 171.21 | 44.10 | 5773.79 |
| hf-1.5b-int4-nf4 | 1 | 9.71 | 0.076 | 94.13 | 94.13 | 12049.01 |
| hf-1.5b-int4-nf4 | 2 | 13.95 | 0.109 | 143.69 | 143.69 | 18392.77 |
| hf-1.5b-int4-nf4 | 4 | 19.38 | 0.151 | 167.54 | 167.54 | 21445.58 |
| hf-1.5b-int4-nf4 | 8 | 25.38 | 0.198 | 214.35 | 214.35 | 27436.93 |
| vllm-1.5b-awq | 1 | 2.96 | 0.023 | 369.51 | 336.46 | 43097.52 |
| vllm-1.5b-awq | 2 | 5.79 | 0.045 | 715.43 | 342.63 | 44236.83 |
| vllm-1.5b-awq | 4 | 9.51 | 0.074 | 734.21 | 348.31 | 44975.90 |
| vllm-1.5b-awq | 8 | 14.48 | 0.113 | 721.58 | 342.40 | 44206.12 |

## 3. Skipped / Unsupported Targets

- **vllm-0.5b-fp8** (`vllm` / `fp8`): `skipped` — FP8 requires SM >= 8.9 (Ada/Hopper); local GPU is NVIDIA GeForce RTX 3050 Laptop GPU (SM 8.6).

## 4. Tradeoff Visualizations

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
