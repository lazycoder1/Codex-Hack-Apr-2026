#!/bin/bash
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not installed" >&2
  exit 1
fi

if ! ollama list | awk '{print $1}' | grep -qx 'gemma4:e4b'; then
  echo "pulling gemma4:e4b..."
  ollama pull gemma4:e4b
fi

exec ollama run gemma4:e4b
