#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$(dirname "$0")"

if [ -f "$ROOT/.env" ]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

source .venv/bin/activate

export EXPERIMENT2_LLM_BASE_URL="${EXPERIMENT2_LLM_BASE_URL:-https://api.cerebras.ai/v1}"
export EXPERIMENT2_LLM_MODEL="${EXPERIMENT2_LLM_MODEL:-gpt-oss-120b}"
export EXPERIMENT2_LLM_API_KEY="${EXPERIMENT2_LLM_API_KEY:-${CEREBRAS_API_KEY:-}}"

if [ -z "${EXPERIMENT2_LLM_API_KEY:-}" ]; then
  echo "Warning: EXPERIMENT2_LLM_API_KEY/CEREBRAS_API_KEY is not set." >&2
fi

PORT="${EXPERIMENT2_BROWSER_PORT:-8000}"

exec uvicorn browser_backend:app --host 127.0.0.1 --port "$PORT"
