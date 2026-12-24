#!/usr/bin/env bash
# One matched continuation and a paired, dev-only comparison. Never replaces the parent.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    prepare|train|score) mode=$1 ;;
    *) echo "Usage: $0 {prepare|train|score} RUN_DIRECTORY" >&2; exit 2 ;;
esac
root="${2:?Specify a run directory}"
export PATH="$PWD/.runtime/rl-venv/bin:$PATH" PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
parent="${PARENT:-.runtime/initial-rl-attribution/lora_adapter}"
terminal="${TERMINAL:-.runtime/focus/p0}"
head="${RL_HEAD:-16843}"
bank="${BANK:-.runtime/post-sft/bank}"
if [[ "$mode" == prepare || ( "$mode" == train && ! -e "$root/data" ) ]]; then
    python -m stockpilot.synthesis augment --bank "$bank" --adapter "$parent" \
        --terminal-policy "$terminal/$head/rl.pt" --output "$root/data" --seed 1801 --per-skill 32
fi
python - "$root/data" "$terminal/$head/rl.pt" <<'PY'
import json,sys
from pathlib import Path
from stockpilot.synthesis.export import digest
data,policy=map(Path,sys.argv[1:])
manifest=json.loads((data/"targeted/manifest.json").read_text())
if manifest["terminal_policy"]!=digest(policy):
    raise ValueError("Allocation policy changed since mining")
PY
if [[ "$mode" == prepare ]]; then exit 0; fi
options=()
if [[ "$mode" == train ]]; then
    device="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"
    export CUDA_VISIBLE_DEVICES="${device%%,*}"
    for arm in native targeted; do
        extra=()
        if [[ "$arm" == targeted ]]; then extra+=(--recovery-context); fi
        python -m training.fit_decision --parent "$root/data/parent.json" --data "$root/data/$arm" \
            --output "$root/$arm" --seed 1801 --sft-lr 0.00001 --sft-only "${extra[@]}"
    done
else
    options+=(--score)
fi
python -m training.compare_augmentation --parent "$parent" --terminal "$terminal" --head-seed "$head" \
    --pair "$root/data" "$root/native" "$root/targeted" --output "$root/dev" \
    --panel-seed 319712674 --engine-seed 1555418462 "${options[@]}"
