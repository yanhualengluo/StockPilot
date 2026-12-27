#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .runtime/logs
if [[ "${OBSERVABILITY:-0}" == 1 ]]; then
    set -a
    source .runtime/lf-client.env
    set +a
    export ES_URL="${ES_URL:-http://127.0.0.1:19257}" LOGSTASH_URL="${LOGSTASH_URL:-http://127.0.0.1:19657}" KIBANA_URL="${KIBANA_URL:-http://127.0.0.1:15657}"
    export STOCKPILOT_LOG="$PWD/.runtime/logs/stockpilot.jsonl"
fi
if [[ "${WMS_DEMO:-0}" == 1 ]]; then
    if [[ -n "${DATABASE_URL:-}${REDIS_URL:-}${STOCKPILOT_HOME:-}${WMS_URL:-}" || "${TENANT_ID:-demo}" != demo ]]; then echo "独立仓储演示仅限本地演示库"; exit 1;fi
    set -a
    source .runtime/wms-client.env
    set +a
fi
extras=(--extra local)
if [[ "${RETRIEVAL:-bm25}" == hybrid || "${CARE_RETRIEVAL:-bm25}" == hybrid ]]; then extras+=(--extra rag); fi
uv sync --frozen --python 3.12 "${extras[@]}"
if [[ ! -f src/stockpilot/static/index.html || frontend/index.html -nt src/stockpilot/static/index.html ]] || find frontend/src -type f -newer src/stockpilot/static/index.html -print -quit | grep -q .; then
    (cd frontend && npm ci && npm run build)
fi
if [[ -x .ml/bin/python ]]; then export ML_PYTHON="${ML_PYTHON:-$PWD/.ml/bin/python}"; fi
export ML_PYTHON="${ML_PYTHON:-$PWD/.venv/bin/python}"
export RETRIEVAL="${RETRIEVAL:-bm25}"
mode=${1:-}
if [[ -z "$mode" && -s .runtime/care-gpu ]]; then
    gpu=$(<.runtime/care-gpu)
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then echo "无效的售后推理 GPU 编号"; exit 1; fi
    export GPU_ID="${GPU_ID:-$gpu}"
    mode=--care
fi
if [[ -z "${DATABASE_URL:-}${STOCKPILOT_HOME:-}${CARE_OLIST_DIR:-}" && -f olist-agent/data/raw/olist_orders_dataset.csv ]]; then
    export CARE_OLIST_DIR="$PWD/olist-agent/data/raw"
fi
if [[ "$mode" == "--care" ]]; then
    export CARE_BASE_ONLY=1 LLM_MODEL="${CARE_MODEL:-qwen-base}"
    export MODEL_PORT="${MODEL_PORT:-18168}" GPU_UTIL="${GPU_UTIL:-0.53}"
fi
if [[ ( "$mode" == "--full" || "$mode" == "--care" ) && -z "${LLM_URL:-}" ]]; then
    export MODEL_PORT="${MODEL_PORT:-18767}" GPU_UTIL="${GPU_UTIL:-0.55}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"
    export LLM_URL="http://127.0.0.1:$MODEL_PORT/v1"
    if curl --noproxy '*' --fail --silent "$LLM_URL/models" >/dev/null; then echo "模型端口占用。若要复用请指定 LLM_URL。"; exit 1; fi
    if [[ "$mode" == --care ]]; then
        export CARE_MODEL=qwen-base LLM_MODEL=qwen-base
    elif [[ ! -f "${ADAPTER:-.runtime/adapter}/adapter_config.json" ]]; then
        export LLM_MODEL=qwen-base
    fi
    scripts/serve.sh > .runtime/vllm.log 2>&1 &
    model=$!
    cleanup() {
        if [[ -n "${web:-}" ]]; then kill -TERM "$web" 2>/dev/null || true; fi
        kill -TERM "$model" 2>/dev/null || true
        wait || true
    }
    trap cleanup EXIT
    trap 'exit 130' INT TERM
    for _ in $(seq 1 150); do
       if curl --noproxy '*' --fail --silent "$LLM_URL/models" >/dev/null; then break; fi
       if ! kill -0 "$model" 2>/dev/null; then tail -16 .runtime/vllm.log; exit 1; fi
       sleep 2
    done
    curl --noproxy '*' --fail --silent "$LLM_URL/models" >/dev/null
    .venv/bin/uvicorn stockpilot.api:app --host 127.0.0.1 --port "${PORT:-8098}" &
    web=$!
    wait "$web"
else
    exec .venv/bin/uvicorn stockpilot.api:app --host 127.0.0.1 --port "${PORT:-8098}"
fi
