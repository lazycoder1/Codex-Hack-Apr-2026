# Experiment 4 Server Spec

## Goal

Keep the existing Unmute browser input/output contract, but simplify the backend loop:

- stream room audio in through the existing websocket protocol
- chunk room speech through local Whisper base
- poll Cerebras `gpt-oss-120b` every measured average time-to-first-output interval
- let the prompt decide whether to barge in
- if the model returns `.`, do nothing
- if the model returns text, stream it straight into Kokoro and out to the frontend

## Contract

Experiment 4 keeps the same practical browser-facing contract as the current Unmute frontend:

- `GET /v1/health`
- `GET /v1/voices`
- `POST /v1/voices`
- `WS /v1/realtime` with subprotocol `realtime`

Client messages accepted:

- `session.update`
- `session.start`
- `session.stop`
- `input_audio_buffer.append`
- `audio.append`
- `voice.suppress`
- `voice.wake`
- `voice.cancel_active_speech`
- `scene.update`
- `context.push_turn`

Server messages emitted:

- `session.updated`
- `conversation.item.input_audio_transcription.delta`
- `response.created`
- `response.text.delta`
- `response.text.done`
- `response.audio.delta`
- `response.audio.done`
- `input_audio_buffer.speech_started`
- `input_audio_buffer.speech_stopped`
- `unmute.additional_outputs`
- `unmute.interrupted_by_vad`
- `error`

## Pipeline

```text
browser mic
  -> input_audio_buffer.append (Opus)
  -> server frame splitter + VAD
  -> local Whisper base via marker-driven chunk flushes
  -> transcript chunks every poll interval
  -> Cerebras gpt-oss-120b polling call
  -> "." => ignore
  -> text => stream chunker -> Kokoro -> response.audio.delta
```

## Poll Interval

Default poll interval resolution:

1. `EXPERIMENT4_POLL_INTERVAL_MS` env var if set
2. `latency_results.json` average TTFO if present
3. fallback `250ms`

This makes the experiment directly consume the measured Cerebras latency without hard-coding it into the server.

Current measured value in this repo: about `645 ms` average TTFO for `gpt-oss-120b` on a 20-run streaming benchmark.

## Prompt Contract

Each Cerebras call is a single interruption check.

The model must output one of two things:

- `.` to stay silent for this check
- one short spoken sentence to interrupt now

No extra JSON, tags, or reasoning are required.

## Known Tradeoff

This is intentionally less deterministic than the rule-heavy experiment 3 path. It is optimized for the fastest possible prototype, not for strict stop/wake semantics from room speech.
