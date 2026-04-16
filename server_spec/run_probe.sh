#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ -x "$HERE/.venv/bin/python" ]; then
  PY="$HERE/.venv/bin/python"
elif [ -x "$ROOT/experiment 2/.venv/bin/python" ]; then
  PY="$ROOT/experiment 2/.venv/bin/python"
else
  PY="python3"
fi

exec "$PY" "$HERE/voice_server_probe.py" "$@"
