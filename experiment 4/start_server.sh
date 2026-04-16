#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -f ../.env ]; then
  set -a
  # shellcheck disable=SC1091
  source ../.env
  set +a
fi

if [ -d .venv ]; then
  source .venv/bin/activate
elif [ -d "../experiment 3/.venv" ]; then
  source ../experiment\ 3/.venv/bin/activate
elif [ -d "../experiment 2/.venv" ]; then
  source ../experiment\ 2/.venv/bin/activate
else
  echo "No virtualenv found. Create one in 'experiment 4/.venv' or reuse an existing experiment venv." >&2
  exit 1
fi

PORT="${EXPERIMENT4_PORT:-8000}"
HOST="${EXPERIMENT4_HOST:-127.0.0.1}"

exec uvicorn server:app --host "$HOST" --port "$PORT"
