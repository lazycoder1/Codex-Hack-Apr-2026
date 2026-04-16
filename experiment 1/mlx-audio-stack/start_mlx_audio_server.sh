#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

exec mlx_audio.server --host 127.0.0.1 --port 8001
