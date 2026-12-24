#!/usr/bin/env bash
# Reproduce the registered study, or replay its completed forecasts on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.runtime/rl-venv/bin:$PATH" PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
reference=results/validation
release=.runtime/synth-check
if [[ ${1:-} == replay ]]; then
    root="${2:-.runtime/validation}"
    if [[ -d "$root/report" ]]; then reference="$root/report"; fi
    python -m stockpilot.validation.report "$root/study" "$root/heldout" "$root/replay"
    cmp "$root/replay/summary.json" "$reference/summary.json"
    cmp "$root/replay/families.jsonl" "$reference/families.jsonl"
    exit 0
fi
if [[ ${1:-} != train || -z ${2:-} ]]; then
    echo "Usage: bash scripts/validate_policy.sh replay | train NEW_OUTPUT_DIR" >&2
    exit 2
fi
root=$2
model=${MODEL:-"$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"}
mkdir "$root"
python -m stockpilot.validation.data "$root/study" "$release/v8"
cmp "$root/study/design.json" "$reference/design.json"
arms=(base=base "v7=$release/fit-v7/arm-0/dpo")
for arm in expr native; do
    codec="$arm"
    if [[ $arm == native ]]; then codec=plain; fi
    for seed in 1801 2903 4007; do
        label="$arm$seed"
        micro_tokens=3600
        if [[ $label == native4007 ]]; then micro_tokens=2000; fi
        python -m stockpilot.validation.train "$root/study" "$model" "$root/$label" \
            --codec "$codec" --seed "$seed" --epochs 1 --micro-tokens "$micro_tokens"
        arms+=("$label=$root/$label/epoch1")
    done
done
python -m stockpilot.validation.evaluate "$root/study" "$model" "$root/heldout" \
    "${arms[@]}" --split eval --memory 0.52 --protocol "$reference/protocol.json"
python -m stockpilot.validation.report "$root/study" "$root/heldout" "$root/report"
