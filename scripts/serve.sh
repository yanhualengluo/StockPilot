#!/usr/bin/env bash
set -euo pipefail
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
args=()
if [[ -f "${ADAPTER:-.runtime/adapter}/adapter_config.json" ]]; then
  args+=(--enable-lora --lora-modules "stockpilot=${ADAPTER:-.runtime/adapter}" --max-lora-rank 8)
fi
exec "${ML_PYTHON:-.ml/bin/python}" -m vllm.entrypoints.cli.main serve \
 "${BASE_MODEL:-.runtime/qwen-base}" --served-model-name qwen-base \
 --host "${MODEL_HOST:-127.0.0.1}" --port "${MODEL_PORT:-18765}" \
 --enable-auto-tool-choice --tool-call-parser hermes --dtype bfloat16 \
 --max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization "${GPU_UTIL:-0.64}" \
 --enforce-eager "${args[@]}"
