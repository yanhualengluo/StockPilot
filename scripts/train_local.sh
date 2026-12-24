#!/usr/bin/env bash
# Single-GPU StockPilot run using the locally verified Qwen3-4B snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .runtime/rl-venv/bin/python ]]; then
    export PATH="$PWD/.runtime/rl-venv/bin:$PATH"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
device="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-}}"
if [[ -z "$device" ]]; then
    device="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        sort -t, -k2nr | awk 'NR==1 {print $1}')"
fi
export CUDA_VISIBLE_DEVICES="${device%%,*}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export no_proxy='*' NO_PROXY='*'
echo "StockPilot local training on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
if [[ "${1:-}" == "--legacy" ]]; then
    shift
    exec python -m stockpilot.rl --legacy --config training/local.toml --output .runtime/continual-local "$@"
fi
exec python -m stockpilot.rl "$@"
