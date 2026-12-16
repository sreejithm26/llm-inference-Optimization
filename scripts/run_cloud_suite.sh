#!/usr/bin/env bash
set -euo pipefail

# Run full cloud suite (HF + vLLM + TensorRT-LLM across FP16, FP8, INT8-SQ, AWQ, GPTQ)
CONFIG="${1:-configs/cloud_l4_a100_h100.yaml}"

python3 -m pip install --no-deps -e .
python3 -m llm_opt.cli run --config "$CONFIG"
