# Server Spec Probe

Root-level harness for checking whether a voice server still satisfies the
minimum browser-facing contract and for measuring the same synthetic round-trip
against multiple backends.

This directory is intentionally outside the experiment folders so it can stay as
the parent place to run spec checks against:

- `experiment 2` browser backend
- the original Unmute backend
- any later server that claims compatibility

## What it checks

For a target `base_url`, the probe verifies:

- `GET /v1/health`
- `GET /v1/voices`
- `WS /v1/realtime` with `realtime` subprotocol
- `session.update -> session.updated`
- synthetic audio input generated with `kokoro-onnx`, then encoded through the same
  Opus path as the browser
- transcript deltas
- `response.created`
- `response.text.delta`
- `response.audio.delta`
- `response.audio.done`

It also records timings for:

- `session_updated_ms`
- `speech_started_ms`
- `speech_stopped_ms`
- `first_transcript_ms`
- `response_created_ms`
- `first_response_text_ms`
- `first_response_audio_ms`
- `response_audio_done_ms`

And when audio is actually returned, it can now decode the streamed Opus pages and
write a WAV artifact as proof of reply.

The JSON output also includes:

- `input_audio_source`
- `input_voice`
- `failure_stage`
- `full_response_text`
- `audio_packets_received`
- `audio_samples_decoded`
- `audio_duration_sec`
- `audio_rms`
- `audio_peak`
- `audio_artifact_path`

## Environment

The scripts prefer `experiment 2/.venv` because it already contains:

- `kokoro-onnx`
- `sphn`
- `websockets`
- `httpx`

## Run a single probe

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/server_spec'
bash ./run_probe.sh http://127.0.0.1:8000 \
  --artifact-dir ./results/artifacts
```

## Run the original Unmute backend on a separate port

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/server_spec'
bash ./start_unmute_reference.sh
```

That starts the original Unmute backend at:

```text
http://127.0.0.1:8002
```

It reuses the local STT/TTS adapters and Ollama.

## Compare the two local servers

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/server_spec'
bash ./compare_local_servers.sh
```

By default it compares:

- `experiment2`: `http://127.0.0.1:8000`
- `unmute_reference`: `http://127.0.0.1:8002`

Probe JSON results are written into:

```text
server_spec/results/
```

If the server actually speaks, decoded WAV proof files are written into:

```text
server_spec/results/artifacts/
```
