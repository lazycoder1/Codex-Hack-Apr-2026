# Experiment 3 Server Spec

## Goal

Build one local investor voice server for one Mac that can:

- continuously listen to the room
- react quickly to direct address
- interrupt on bad claims
- stop immediately on command
- remain suppressed until explicit wake
- emit a stable event stream to the game layer

This repo owns one investor AI only. The second investor can be attached later through
the game layer using the same contract.

## Chosen Stack

- transport: `FastAPI` + WebSocket
- fast STT lane: local `Whisper tiny`
- slower context STT lane: local `Whisper base`
- generation: local `supergemma4-26b-uncensored:q4km` via `ollama.chat(..., stream=True)`
- TTS: local `kokoro-onnx`
- playback: `sounddevice`
- concurrency: one `asyncio` control loop plus dedicated worker threads for STT/TTS/playback

## Why This Stack

- `experiment 2` already proves the streaming `LLM -> chunker -> Kokoro -> playback`
  path and hard interruption behavior.
- `experiment 1/unmute/local_services/adapters.py` already proves local Whisper and
  Kokoro wiring with minimal dependencies.
- the old Unmute handler is useful reference material, but its turn-end flushes and
  quest restarts are too slow for live barging.

## Non-Goals

- perfect diarization
- production-grade meeting transcription
- general assistant chat
- multi-investor coordination inside one process

## System Shape

```text
room mic
  -> frame splitter + VAD
  -> fast lane buffer -----------------------> whisper tiny partials
  -> slow lane buffer -----------------------> whisper base chunked transcript

whisper tiny partials
  -> direct-address detector
  -> stop / suppress detector
  -> wake detector
  -> fast transcript events

whisper base chunks
  -> context transcript events
  -> semantic gate
  -> interruption candidate

candidate accepted
  -> prompt builder
  -> ollama stream
  -> text chunker
  -> kokoro worker
  -> playback worker
  -> ai speech events
```

## Core Rule

The hot path must stay deterministic.

These should be rules plus state, not model inference:

- `stop`
- `suppress`
- `wake`
- direct address name matching
- `cancel active speech`
- `thread brake`
- stale audio invalidation

If a classifier is added later, it belongs only in the slower semantic lane.

## Runtime Tasks

### 1. Audio Ingest Task

- receives 24 kHz mono frames from the client
- computes cheap energy/VAD features
- fans frames into fast and slow buffers

### 2. Fast Lane STT Task

- runs `Whisper tiny`
- emits provisional partial transcript events every `200ms` to `300ms`
- powers:
  - stop and suppress detection
  - wake detection
  - direct address detection
  - fast room transcript

The fast lane must not wait for final punctuation or full-turn completion.

### 3. Slow Lane STT Task

- runs `Whisper base`
- works on chunked windows around `800ms` to `1500ms`
- emits higher-confidence transcript turns
- powers:
  - contradiction detection
  - false premise persistence
  - reinforcement across speakers
  - support-the-other-investor decisions

### 4. Decision Task

- consumes fast and slow transcript events
- evaluates state guards
- emits `interruption.candidate` and `interruption.decision`
- builds short generation prompts only when speaking is allowed

### 5. LLM Stream Task

- streams from `supergemma4-26b-uncensored:q4km`
- prompt stays short and highly constrained
- emits text deltas
- is cancelable by `speech_epoch`

### 6. TTS Task

- chunks text by clause, not paragraph
- synthesizes the next short chunk immediately
- never waits for the full response

### 7. Playback Task

- owns the audio device
- plays queued Kokoro chunks
- calls `sd.stop()` on cancel
- drops stale chunks whose epoch no longer matches current speech

## State Machine

### States

- `LISTENING`
- `SPEAKING`
- `CANCELING`
- `SUPPRESSED`

### Orthogonal Guards

- `speech_epoch`: increment on every cancel, suppress, wake, or replacement speech
- `thread_brake`: after one direct reply, block autonomous follow-up until explicit re-engagement

### Transition Rules

- `LISTENING -> SPEAKING`
  only if `suppressed=false`, `thread_brake=false`, no speech is active, and the
  trigger passed threshold
- `SPEAKING -> CANCELING`
  on `stop`, stronger interrupt, explicit cancel, or replacement speech
- `CANCELING -> SUPPRESSED`
  on `stop`, `shut up`, `be quiet`, `keep quiet`, `stay low`
- `CANCELING -> LISTENING`
  after normal interruption cancel completes
- `LISTENING -> SUPPRESSED`
  on explicit suppress command
- `SUPPRESSED -> LISTENING`
  only on explicit wake intent such as `come back`, `answer`, `respond`, `talk`, `speak`

Name mention alone must not wake the AI.

## Latency Budget

### Must-Hit

- `stop/cancel to silence`: under `500ms`
- suppression state change: under `500ms`

### Strong Target

- direct address detection: under `400ms`
- direct-address speech start: under `1500ms`

### Acceptable for Demo

- passive semantic interruption: under `3000ms`

## HTTP / WS Contract

### Endpoints

- `GET /v1/health`
- `GET /v1/voices`
- `WS /v1/realtime`

### WebSocket Commands

```ts
type VoiceServerCommand =
  | { type: "session.start"; sessionId: string; participantId: string; scenePrompt: string }
  | { type: "session.stop" }
  | { type: "audio.append"; pcm16leBase64: string; sampleRate: number }
  | { type: "voice.suppress"; reason?: string }
  | { type: "voice.wake"; reason?: string }
  | { type: "voice.cancel_active_speech"; reason?: string }
  | { type: "scene.update"; scenePrompt: string }
  | { type: "context.push_turn"; turn: VoiceTurn };
```

### Event Types

```ts
type VoiceTurn = {
  id: string;
  speakerId?: string;
  speakerLabel: string;
  role: "human" | "ai" | "room" | "unknown";
  text: string;
  source: "fast_room" | "speaker_context" | "ai_output";
  provisional: boolean;
  timestamp: number;
};

type VoiceServerEvent =
  | { type: "turn.fast"; turn: VoiceTurn }
  | { type: "turn.context"; turn: VoiceTurn }
  | { type: "direct_address.detected"; text: string; confidence: number }
  | { type: "stop.detected"; text: string; confidence: number }
  | { type: "wake.detected"; text: string; confidence: number }
  | { type: "interruption.candidate"; reason: string; confidence: number; blockedBy?: string[] }
  | { type: "interruption.decision"; reason: string; allowed: boolean; blockedBy?: string[] }
  | { type: "speech.started"; speechId: string; reason: string }
  | { type: "speech.chunk"; speechId: string; text: string; chunkIndex: number }
  | { type: "speech.stopped"; speechId: string; reason: string }
  | { type: "suppression.changed"; suppressed: boolean; reason?: string }
  | { type: "thread_brake.changed"; engaged: boolean }
  | { type: "error"; message: string };
```

Every event should also carry:

- `session_id`
- `server_id`
- `participant_id`
- `state_before`
- `state_after`
- `latency_ms`
- `speech_epoch`

## Trigger Taxonomy

Use this normalized reason set:

- `direct_address`
- `false_premise`
- `contradiction`
- `impossible_mechanism`
- `unit_economics`
- `safety_risk`
- `legal_risk`
- `ethical_risk`
- `buzzword_abuse`
- `fraud_energy`
- `support_other_investor`

## Prompt Policy

Keep prompts short. The server should not send full chat history by default.

Recommended prompt shape:

1. stable persona header
2. current scene
3. latest relevant transcript window
4. one trigger reason
5. one output constraint such as `Reply in 1 spoken sentence under 12 words.`

Persona should be prompt-conditioned first, not fine-tuned into the hot path.

For each investor instance, define a small behavior packet:

- `name`
- `archetype`
- `tone`
- `taboo_phrases`
- `favorite attack angles`
- `sentence length bias`
- `catchphrase allowance`
- `support-other-investor style`

Example split:

- Investor A: `skeptical operator`, finance-first, concise, credibility-heavy
- Investor B: `savage TV investor`, roast-heavy, punchline-first, more theatrical

If you want `Kevin O'Leary` energy, encode that as an archetype prompt and style
examples, not as model fine-tuning in v1.

For direct address:

- prefer one sentence
- prefer under `10` to `12` spoken words

For passive interruptions:

- prefer one punchy opener
- optionally allow one follow-up clause if Kokoro is already speaking smoothly

## Fast-Lane Detection Rules

### Stop / Suppress

Exact or fuzzy variants of:

- `stop`
- `shut up`
- `keep quiet`
- `stay low`
- `be quiet`
- `enough`
- `that's it`

If detected:

1. increment `speech_epoch`
2. call playback stop immediately
3. cancel LLM and TTS tasks
4. enter `SUPPRESSED`
5. keep listening

### Wake

Require explicit intent plus optional name:

- `come back`
- `answer`
- `help`
- `respond`
- `talk`
- `speak`

If suppressed, casual mentions like `Investor?` do nothing.

### Direct Address

Use role and name lexicon:

- `investor`
- character name
- server-owned alias

Trigger on phrases like:

- `Investor, answer this`
- `Operator, are you there`
- `Can you summarize that`

## Quickest Build Plan

### Step 1

Copy or adapt these parts directly:

- chunker and playback invalidation from
  [`experiment 2/streaming_tts_spike.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%202/streaming_tts_spike.py)
- local Whisper and Kokoro adapters from
  [`experiment 1/unmute/local_services/adapters.py`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment%201/unmute/local_services/adapters.py)

### Step 2

Wrap them in one new server process:

- FastAPI app
- one `/v1/realtime` websocket
- one session object per connection

### Step 3

Implement the state machine first, before semantic intelligence:

- stop
- suppress
- wake
- direct address
- cancel current speech
- thread brake

### Step 4

Add the slower semantic lane:

- false premise
- contradiction
- safety or legal risk
- other-investor support

### Step 5

Add a deterministic test harness for the six scenarios in
[`voice-readme.md`](/Users/gauthamgsabahit/workspace/hacks/BargeAI/voice-readme.md)

## Do Not Do

- do not block on final ASR before handling `stop`
- do not wait for full LLM completion before starting TTS
- do not make transcript logs the source of control truth
- do not wake on name mention alone
- do not let the AI keep chatting after one answered interruption
