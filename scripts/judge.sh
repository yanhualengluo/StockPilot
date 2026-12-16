#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${JUDGE_GPU:-1}" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec "${ML_PYTHON:-.ml/bin/python}" -m vllm.entrypoints.cli.main serve \
 "${JUDGE_MODEL:-.runtime/Qwen3-8B-FP8}" --host 127.0.0.1 --port "${JUDGE_PORT:-18768}" \
 --served-model-name reviewer --max-model-len 3072 --max-num-seqs 4 --gpu-memory-utilization "${JUDGE_UTIL:-0.54}" --enforce-eager
