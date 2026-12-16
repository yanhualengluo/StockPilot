#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .runtime
uv run --frozen --extra local --extra rag --with playwright==1.50.0 playwright install chromium
uv run --frozen --extra local --extra rag --with playwright==1.50.0 python -m pytest -q tests/browser_flow.py --tb=short
