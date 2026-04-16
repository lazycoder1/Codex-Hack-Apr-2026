#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -d .venv ]; then
  source .venv/bin/activate
elif [ -d "../experiment 2/.venv" ]; then
  source ../experiment\ 2/.venv/bin/activate
else
  echo "No virtualenv found. Create one in 'experiment 3/.venv' or reuse 'experiment 2/.venv'." >&2
  exit 1
fi

PORT="${EXPERIMENT3_PORT:-8000}"

exec uvicorn server:app --host 127.0.0.1 --port "$PORT"
