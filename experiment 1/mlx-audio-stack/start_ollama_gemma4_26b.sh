#!/bin/bash
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not installed" >&2
  exit 1
fi

if ! ollama list | awk '{print $1}' | grep -qx 'gemma4:26b'; then
  echo "pulling gemma4:26b..."
  ollama pull gemma4:26b
fi

exec ollama run gemma4:26b
