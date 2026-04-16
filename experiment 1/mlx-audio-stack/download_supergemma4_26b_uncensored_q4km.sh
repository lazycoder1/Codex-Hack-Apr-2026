#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="$SCRIPT_DIR/models/supergemma4-26b-uncensored-gguf-v2"
REPO_ID="Jiunsong/supergemma4-26b-uncensored-gguf-v2"
FILENAME="supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf"
DIRECT_URL="https://huggingface.co/Jiunsong/supergemma4-26b-uncensored-gguf-v2/resolve/main/supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf?download=true"
TOKEN_FILE="$HOME/.cache/huggingface/token"

mkdir -p "$LOCAL_DIR"

if command -v aria2c >/dev/null 2>&1; then
  if [ ! -f "$TOKEN_FILE" ]; then
    echo "missing Hugging Face token at $TOKEN_FILE" >&2
    exit 1
  fi

  AUTH_HEADER="authorization: Bearer $(tr -d '\n' < "$TOKEN_FILE")"
  exec aria2c \
    --dir "$LOCAL_DIR" \
    --out "$FILENAME" \
    --continue=true \
    --max-connection-per-server=16 \
    --split=16 \
    --min-split-size=64M \
    --file-allocation=none \
    --header "$AUTH_HEADER" \
    "$DIRECT_URL"
elif command -v "$HOME/.local/bin/hf" >/dev/null 2>&1; then
  HF_XET_HIGH_PERFORMANCE=1 HF_XET_NUM_CONCURRENT_RANGE_GETS=64 "$HOME/.local/bin/hf" download "$REPO_ID" "$FILENAME" --local-dir "$LOCAL_DIR"
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_XET_HIGH_PERFORMANCE=1 HF_XET_NUM_CONCURRENT_RANGE_GETS=64 huggingface-cli download "$REPO_ID" "$FILENAME" --local-dir "$LOCAL_DIR"
else
  echo "missing Hugging Face CLI; install with: python3 -m pip install --user 'huggingface_hub[hf_xet]'" >&2
  exit 1
fi
