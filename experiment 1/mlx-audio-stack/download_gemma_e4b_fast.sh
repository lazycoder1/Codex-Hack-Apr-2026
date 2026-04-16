#!/bin/bash
set -euo pipefail

MODEL_TAG="${1:-batiai/gemma4-e4b}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is not installed" >&2
  exit 1
fi

case "$MODEL_TAG" in
  batiai/gemma4-e4b|batiai/gemma4-e4b:q4|batiai/gemma4-e4b:q6|gemma4:e4b|gemma3n:e4b)
    ;;
  *)
    echo "unsupported model tag: $MODEL_TAG" >&2
    echo "supported tags:" >&2
    echo "  batiai/gemma4-e4b       # fastest recommended default" >&2
    echo "  batiai/gemma4-e4b:q6    # slightly slower, higher quality" >&2
    echo "  gemma4:e4b              # official Google/Ollama E4B" >&2
    echo "  gemma3n:e4b             # smaller official Gemma-family edge model" >&2
    exit 1
    ;;
esac

echo "pulling $MODEL_TAG..."
ollama pull "$MODEL_TAG"

echo
echo "download complete"
echo "run with:"
echo "  ollama run $MODEL_TAG"
