#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv-mlx-lm}"
MODEL_ID="${1:-mlx-community/gemma-4-e4b-it-OptiQ-4bit}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is not installed" >&2
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip >/dev/null
python -m pip install -q mlx-lm

echo "downloading $MODEL_ID with mlx-lm..."
mlx_lm.generate \
  --model "$MODEL_ID" \
  --prompt "Say hi." \
  --max-tokens 4

echo
echo "download complete"
echo "run with:"
echo "  source \"$VENV_DIR/bin/activate\""
echo "  mlx_lm.chat --model \"$MODEL_ID\""
