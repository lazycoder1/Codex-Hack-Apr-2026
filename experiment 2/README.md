# Experiment 2

Standalone local spike for:

- OpenAI-compatible streaming text generation
- `Kokoro ONNX` chunked speech synthesis
- non-blocking playback on a background worker
- interruptible playback when the next prompt arrives
- basic stage latency prints

This experiment is intentionally narrow. It validates `LLM -> streaming TTS` first,
without dragging in the current Unmute STT/VAD path.

## Why this exists

The current local Unmute stack is structurally slow for barge-in tuning because:

- local STT is batch
- local TTS is batch
- turn end currently stacks explicit waits

This spike isolates a simpler question:

> If we stream text from a local model and speak it in chunks immediately, how fast
> can we get to first audio, and how cleanly can we interrupt playback?

## Files

- [`streaming_tts_spike.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%202/streaming_tts_spike.py): interactive CLI spike
- [`requirements.txt`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%202/requirements.txt): Python deps for the spike

## Install

Create or activate any Python environment you want, then install:

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 2'
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Defaults are set up for Cerebras-hosted `gpt-oss-120b`:

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 2'
source .venv/bin/activate
export CEREBRAS_API_KEY=...
python streaming_tts_spike.py
```

Or override the model, base URL, and voice:

```bash
python streaming_tts_spike.py \
  --model gpt-oss-120b \
  --base-url https://api.cerebras.ai/v1 \
  --voice af_sarah
```

## Controls

- Enter normal text to send a prompt.
- Type `/stop` to cancel current playback.
- Type `/clear` to reset conversation history.
- Type `/quit` to exit.

Submitting a new prompt also interrupts the previous playback automatically.

## What it prints

For each turn it prints:

- `time_to_first_token_ms`
- `time_to_first_chunk_enqueued_ms`
- `time_to_first_tts_ready_ms`
- `time_to_playback_start_ms`
- total text chunks synthesized

That is enough to compare model choices and chunking behavior before wiring in STT.

## Next step

If this spike looks good, the next experiment should be:

```text
streaming STT partials
-> fast gate
-> if allowed, start model stream
-> chunker
-> streaming TTS worker
-> interruptible playback
```

The fast gate should eventually own:

- direct address
- stop / suppress
- wake
- interrupt candidate

And the slower lane can add semantic confirmation for:

- false premise
- contradiction
- safety / legal risk
- reinforcement across speakers

For that future step, DistilBERT is reasonable for the slower semantic lane, but not
for the fastest acoustic turn-taking path.

## Browser Backend

`experiment 2` now also includes a minimal Unmute-compatible browser backend in
[`browser_backend.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%202/browser_backend.py).

It exposes:

- `GET /v1/health`
- `GET /v1/voices`
- `WS /v1/realtime` with the `realtime` subprotocol

The backend is compatible with the existing Unmute frontend contract at a practical level:

- accepts `session.update`
- accepts `input_audio_buffer.append`
- emits `session.updated`
- emits transcript deltas
- emits `response.created`
- emits `response.text.delta`
- emits `response.audio.delta`
- emits `response.audio.done`

Start it with:

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 2'
source .venv/bin/activate
export CEREBRAS_API_KEY=...
./start_browser_backend.sh
```

By default it binds to `127.0.0.1:8000` so the existing Unmute frontend can talk to
it without frontend code changes.

If port `8000` is already in use:

```bash
EXPERIMENT2_BROWSER_PORT=8010 ./start_browser_backend.sh
```

Important current limitation:

- it still relies on a local STT service at `ws://127.0.0.1:8090/api/asr-streaming`
- it now defaults to a Cerebras OpenAI-compatible endpoint for the LLM:
  - base URL: `https://api.cerebras.ai/v1`
  - model: `gpt-oss-120b`
- it is protocol-compatible, not feature-complete with Unmute
- interruption behavior is still simple
- this is a browser-connectable spike, not the final barge engine
