#!/usr/bin/env bash
set -euo pipefail
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
args=()
adapter="${ADAPTER:-.runtime/adapter}"
if [[ "${CARE_BASE_ONLY:-0}" != 1 && -f "$adapter/adapter_config.json" ]]; then
  rank=$("${ML_PYTHON:-python}" - "$adapter/adapter_config.json" <<'PY'
import json, sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
rank = max([config["r"], *config.get("rank_pattern", {}).values()])
print(max(8, 1 << (rank - 1).bit_length()))
PY
)
  args+=(--enable-lora --lora-modules "stockpilot=$adapter" --max-lora-rank "$rank")
elif [[ "${CARE_BASE_ONLY:-0}" != 1 && -n "${ADAPTER:-}" ]]; then
  echo "Missing adapter_config.json in $adapter" >&2
  exit 1
fi
exec "${ML_PYTHON:-python}" -m vllm.entrypoints.openai.api_server \
 --model "${BASE_MODEL:-.runtime/qwen-base}" --served-model-name qwen-base \
 --host "${MODEL_HOST:-127.0.0.1}" --port "${MODEL_PORT:-18765}" \
 --enable-auto-tool-choice --tool-call-parser hermes --dtype bfloat16 \
 --max-model-len "${MAX_MODEL_LEN:-4096}" --max-num-seqs 8 --gpu-memory-utilization "${GPU_UTIL:-0.64}" \
 --enforce-eager "${args[@]}"
