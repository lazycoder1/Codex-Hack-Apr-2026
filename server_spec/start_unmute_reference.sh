#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNMUTE_DIR="$ROOT/experiment 1/unmute"
LOCAL_SERVICES_DIR="$UNMUTE_DIR/local_services"
REFERENCE_URL="http://127.0.0.1:8002"

if [ -f "$ROOT/.env" ]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

if [ -z "${KYUTAI_LLM_API_KEY:-${CEREBRAS_API_KEY:-}}" ]; then
  echo "Warning: KYUTAI_LLM_API_KEY/CEREBRAS_API_KEY is not set." >&2
fi

if [ ! -d "$LOCAL_SERVICES_DIR/.venv" ]; then
  echo "Missing $LOCAL_SERVICES_DIR/.venv" >&2
  exit 1
fi

if ! lsof -iTCP:8090 -sTCP:LISTEN -n -P >/dev/null 2>&1; then
  (
    cd "$LOCAL_SERVICES_DIR"
    source .venv/bin/activate
    nohup ./start_stt_adapter.sh >/tmp/unmute-stt.log 2>&1 &
  )
fi

if ! lsof -iTCP:8089 -sTCP:LISTEN -n -P >/dev/null 2>&1; then
  (
    cd "$LOCAL_SERVICES_DIR"
    source .venv/bin/activate
    nohup ./start_tts_adapter.sh >/tmp/unmute-tts.log 2>&1 &
  )
fi

if lsof -iTCP:8002 -sTCP:LISTEN -n -P >/dev/null 2>&1; then
  lsof -tiTCP:8002 -sTCP:LISTEN | xargs kill
  sleep 1
fi

(
  cd "$UNMUTE_DIR"
  export KYUTAI_LLM_URL="${KYUTAI_LLM_URL:-https://api.cerebras.ai}"
  export KYUTAI_LLM_MODEL="${KYUTAI_LLM_MODEL:-gpt-oss-120b}"
  export KYUTAI_LLM_API_KEY="${KYUTAI_LLM_API_KEY:-${CEREBRAS_API_KEY:-}}"
  export KYUTAI_DISABLE_STT_VAD="${KYUTAI_DISABLE_STT_VAD:-true}"
  export KYUTAI_TRANSCRIPT_TURN_TIMEOUT_SEC="${KYUTAI_TRANSCRIPT_TURN_TIMEOUT_SEC:-0.3}"
  nohup .venv/bin/uvicorn unmute.main_websocket:app \
    --host 127.0.0.1 \
    --port 8002 \
    --ws-per-message-deflate=false \
    >/tmp/unmute-reference.log 2>&1 &
)

for _ in $(seq 1 40); do
  if curl -sS -m 2 "$REFERENCE_URL/v1/health" >/dev/null 2>&1; then
    echo "Unmute reference backend: $REFERENCE_URL"
    echo "Log: /tmp/unmute-reference.log"
    exit 0
  fi
  sleep 1
done

echo "Unmute reference backend failed to become healthy." >&2
echo "Log: /tmp/unmute-reference.log" >&2
exit 1
