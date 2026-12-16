#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-$HOME/venvs/llm-vllm/bin/python}"
CONFIG="${1:-configs/local_rtx3050.yaml}"

PYTHONPATH=src "$PYTHON_BIN" -m llm_opt.cli run --config "$CONFIG"
