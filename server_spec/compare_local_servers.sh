#!/bin/bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="$HERE/results"
ARTIFACTS_DIR="$RESULTS_DIR/artifacts"
EXPERIMENT2_URL="${EXPERIMENT2_URL:-http://127.0.0.1:8000}"
UNMUTE_REFERENCE_URL="${UNMUTE_REFERENCE_URL:-http://127.0.0.1:8002}"
mkdir -p "$RESULTS_DIR" "$ARTIFACTS_DIR"

if ! curl -sS -m 2 "$UNMUTE_REFERENCE_URL/v1/health" >/dev/null 2>&1; then
  bash "$HERE/start_unmute_reference.sh"
fi

bash "$HERE/run_probe.sh" "$EXPERIMENT2_URL" \
  --json-out "$RESULTS_DIR/experiment2.json" \
  --artifact-dir "$ARTIFACTS_DIR"
bash "$HERE/run_probe.sh" "$UNMUTE_REFERENCE_URL" \
  --json-out "$RESULTS_DIR/unmute_reference.json" \
  --artifact-dir "$ARTIFACTS_DIR"

echo
echo "Wrote:"
echo "  $RESULTS_DIR/experiment2.json"
echo "  $RESULTS_DIR/unmute_reference.json"
