#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 /absolute/path/to/audio.wav" >&2
  exit 1
fi

cd "$(dirname "$0")"
mkdir -p output
source .venv/bin/activate

exec mlx_audio.stt.generate \
  --model mlx-community/whisper-large-v3-turbo-asr-fp16 \
  --audio "$1" \
  --output-path "$(pwd)/output/transcript.txt" \
  --format txt
