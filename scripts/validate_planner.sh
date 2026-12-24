#!/usr/bin/env bash
# Run a paired StockPilot planner study or verify the saved training jobs and predictions on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.runtime/rl-venv/bin:$PATH" PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
study=results/planner
original=.runtime/paired
if [[ ${3:-} == reset ]]; then
    study=results/planner/reset
    original=.runtime/paired-reset
elif [[ -n ${3:-} ]]; then
    echo "Unknown study $3" >&2
    exit 2
fi
root="${2:-$original}"
if [[ ${1:-} == train && -n ${2:-} ]]; then
    mkdir -p "$root"
    for file in protocol.json replication.json; do
        if [[ -f "$root/$file" ]]; then
            cmp "$study/$file" "$root/$file"
        else
            cp "$study/$file" "$root/$file"
        fi
    done
    read -r parent scout samples repairs dynamic lr test_seed replication_seed < <(
        python - "$study" <<'PY'
from pathlib import Path
import sys, json
folder = Path(sys.argv[1])
study = json.loads((folder / "protocol.json").read_text())
replication = json.loads((folder / "replication.json").read_text())
print(study["parent"],study["train_scout"],study["samples"],study["corrections"],
      study.get("after_reset",0),study["learning_rate"],study["test_seed"],replication["test_seed"])
PY
    )
    python training/planner_rollout.py --split train --seed "$scout" --counts 0 0 320 192 \
        --adapter "parent=$parent" --output "$root/scout"
    python training/prepare_planner.py --scout "$root/scout/parent.jsonl" --output "$root/data" \
        --seeds 1801 2903 4007 --count "$samples" --repairs "$repairs" --dynamic "$dynamic"
    adapters=(--adapter "parent=$parent")
    for seed in 1801 2903 4007; do
        for arm in control recovery; do
            name="$arm$seed"
            flags=()
            if [[ $arm == recovery ]]; then flags+=(--recovery-context); fi
            python training/fit_decision.py --parent "$root/data/parent.json" --data "$root/data/$seed" \
                --output "$root/$name" --seed "$seed" --sft-lr "$lr" --sft-only "${flags[@]}"
            adapters+=(--adapter "$name=$root/$name/supervised/lora_adapter")
        done
    done
    python training/planner_rollout.py --split eval --seed "$test_seed" --counts 32 32 96 96 \
        --output "$root/test" "${adapters[@]}"
    python training/planner_rollout.py --split eval --seed "$replication_seed" --counts 0 0 64 64 \
        --output "$root/replication" "${adapters[@]}"
elif [[ ${1:-} != replay ]]; then
    echo "Usage: bash scripts/validate_planner.sh replay [ROOT] [reset] | train OUTPUT_DIR [reset]" >&2
    exit 2
fi
cmp "$study/protocol.json" "$root/protocol.json"
cmp "$study/replication.json" "$root/replication.json"
python training/audit_planner.py --root "$root" --replication --output "$root/summary.json"
if [[ ${1:-} == replay && $root == "$original" && -f "$study/summary.json" ]]; then
    cmp "$root/summary.json" "$study/summary.json"
fi
