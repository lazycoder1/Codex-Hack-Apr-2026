#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p output
source .venv/bin/activate

TEXT="${1:-Hello from Kokoro on Apple Silicon.}"

exec mlx_audio.tts.generate \
  --model mlx-community/Kokoro-82M-bf16 \
  --text "$TEXT" \
  --voice af_heart \
  --lang_code a \
  --output_path "$(pwd)/output" \
  --file_prefix kokoro_sample
