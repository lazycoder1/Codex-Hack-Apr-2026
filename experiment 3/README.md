# Experiment 3

Single-server investor voice backend for the hackathon demo.

This experiment is the first one that should be treated as a real build target, not
just a spike. It specs one investor AI server for one Mac with these constraints:

- reuse local `Whisper tiny` and `Whisper base` for STT
- reuse local `kokoro-onnx` for TTS
- reuse local `supergemma4-26b-uncensored:q4km` in Ollama for generation
- keep `stop` and `cancel` under `500ms`
- keep direct-address reply start as low as possible without waiting for full-turn ASR
- expose a stable event contract for the game layer

## Decision

Do not revive the old `experiment 1/unmute` path for this demo server.

It is useful as reference code, but it is structurally optimized for turn-based voice
exchange. For this repo, the fastest path is:

1. take the streaming `LLM -> chunker -> Kokoro -> interruptible playback` path from
   [`experiment 2/streaming_tts_spike.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%202/streaming_tts_spike.py)
2. take the smallest practical local STT and TTS adapters from
   [`experiment 1/unmute/local_services/adapters.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%201/unmute/local_services/adapters.py)
3. add a new barge-in state machine and realtime server contract

## Important Constraint

`sub-500ms` is realistic for `stop`, `cancel`, suppression changes, and barge decision
commit. It is not a realistic target for first spoken semantic audio from local
`supergemma4-26b-uncensored:q4km` on this machine.

For audible response start, the practical targets are:

- `stop/cancel to silence`: under `500ms`
- `direct-address to speech start`: about `900ms` to `1500ms`
- `passive semantic barge`: about `1500ms` to `3000ms`

If strict sub-500ms audible reply is mandatory, add cached opener clips or switch the
generation model for the first clause.

## Files

- [`server-spec.md`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/server-spec.md): concrete architecture, state machine, API, and setup plan
- [`training-data-plan.md`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/training-data-plan.md): what to generate if a DistilBERT-class model is introduced later
- [`server.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/server.py): frontend-compatible FastAPI backend
- [`session.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/session.py): realtime session logic, STT proxying, suppression, and generation flow
- [`audio_pipeline.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/audio_pipeline.py): chunking and Kokoro helpers
- [`detectors.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/detectors.py): rule-based stop, wake, and direct-address detection
- [`prompting.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%203/prompting.py): persona prompt builder

## Current Backend

`experiment 3` now exposes the same practical browser contract as the current Unmute frontend:

- `GET /v1/health`
- `GET /v1/voices`
- `POST /v1/voices`
- `WS /v1/realtime` with the `realtime` subprotocol

The websocket path accepts:

- `session.update`
- `input_audio_buffer.append`
- `session.start`
- `session.stop`
- `voice.suppress`
- `voice.wake`
- `voice.cancel_active_speech`
- `scene.update`
- `context.push_turn`

The frontend-visible server events include:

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

## Run

If you already have the `experiment 2` virtualenv, reuse it:

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 3'
./start_server.sh
```

Or create a dedicated environment:

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 3'
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start_server.sh
```

The default expectation is that a local STT adapter is available at
`ws://127.0.0.1:8090/api/asr-streaming`. The existing adapter under
[`experiment 1/unmute/local_services/adapters.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%201/unmute/local_services/adapters.py)
fits that role.
