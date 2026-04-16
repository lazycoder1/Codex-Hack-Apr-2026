#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_NAME="supergemma4-26b-uncensored:q4km"
MODEL_FILE="$SCRIPT_DIR/models/supergemma4-26b-uncensored-gguf-v2/supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf"
MODELFILE_PATH="$SCRIPT_DIR/Modelfile.supergemma4-26b-uncensored-q4km"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not installed" >&2
  exit 1
fi

if [ ! -f "$MODEL_FILE" ]; then
  echo "missing GGUF: $MODEL_FILE" >&2
  exit 1
fi

if ! ollama list | awk '{print $1}' | grep -qx "$MODEL_NAME"; then
  echo "creating Ollama model $MODEL_NAME from local GGUF..."
  ollama create "$MODEL_NAME" -f "$MODELFILE_PATH"
fi

exec ollama run "$MODEL_NAME"
