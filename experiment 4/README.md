# Experiment 4

This experiment is the minimal prompt-driven investor pipeline:

- Unmute-compatible realtime websocket contract
- local Whisper base input via the existing STT adapter
- Cerebras `gpt-oss-120b` generation polled on the measured first-output cadence
- local Kokoro output streamed back to the frontend
- model returns either `.` or spoken text, and only text flows into TTS

The measured `gpt-oss-120b` benchmark currently lands at `645.34 ms` average time to first streamed text delta over 20 runs, and the server uses that value as the default poll interval unless overridden.

## Files

- [`server.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%204/server.py): FastAPI server with `/v1/health`, `/v1/voices`, and `/v1/realtime`
- [`session.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%204/session.py): realtime session loop, STT polling, Cerebras streaming, and Kokoro streaming
- [`prompting.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%204/prompting.py): prompt contract for `.` vs spoken interruption
- [`server-spec.md`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%204/server-spec.md): backend shape and browser contract
- [`latency_benchmark.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%204/latency_benchmark.py): 20-run TTFO benchmark runner
- [`latency_results.json`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%204/latency_results.json): latest captured samples and summary

## Run Server

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 4'
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start_server.sh
```

Required runtime inputs:

- `CEREBRAS_API_KEY`
- local STT adapter at `ws://127.0.0.1:8090/api/asr-streaming`
- Kokoro assets in `~/.cache/kokoro-onnx`, or set `EXPERIMENT4_KOKORO_MODEL_PATH` and `EXPERIMENT4_KOKORO_VOICES_PATH`

Useful overrides:

```bash
EXPERIMENT4_PORT=8014 ./start_server.sh
EXPERIMENT4_POLL_INTERVAL_MS=645 ./start_server.sh
EXPERIMENT4_REASONING_EFFORT=low ./start_server.sh
```

## Run Benchmark

The benchmark reads `CEREBRAS_API_KEY` from the environment and does not print it.

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 4'
python3 latency_benchmark.py
```

Optional overrides:

```bash
python3 latency_benchmark.py --runs 20 --model gpt-oss-120b --prompt 'Reply with one short word: ready.'
```

## Measurement Rule

Latency is measured from request start until the first non-empty streamed text delta arrives.

That means:

- empty deltas are ignored
- `[DONE]` without text is treated as a failure
- the result reflects first-output latency, not full completion time

## Caveats

- This benchmark does not exercise STT or TTS.
- It uses a short synthetic prompt, so it measures model streaming startup more than end-user conversation latency.
- `gpt-oss-120b` returned reasoning-only output on the default prompt until `reasoning_effort=low` was used, so that setting is part of the benchmark contract.
- Network conditions and account-side throttling can move the number between runs.
