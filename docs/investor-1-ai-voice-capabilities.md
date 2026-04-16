# Investor 1 AI Voice Capabilities For The Hackathon Build

This document explains the Investor 1 voice pipeline for the hackathon build.

The goal here is not a production voice assistant. The goal is to make one investor AI feel fast, interruptive, and believable in a live demo.

For the hackathon, the main success criteria are:

- the AI feels like it is listening to the room
- it can barge in fast enough to feel live
- it shuts up immediately when told
- it can resume only on explicit wake
- the first spoken audio starts quickly enough that the interruption feels intentional

This doc also explains where the trained DistilBERT interrupt gate fits, but the important practical point is that the current realtime runtime already works without it.

The repo split is:

- `experiment 4` contains the current realtime voice runtime
- `training/distilbert_interrupt_gate` contains the trained interruption gate and runtime integration notes

So for the hackathon:

- the live system already has realtime listening, interruption, cancel, suppression, wake, and streamed Kokoro playback
- the DistilBERT gate is the optimization layer that can be inserted before the expensive LLM call

## What Investor 1 Can Do

- continuously listen to the room microphone
- detect speech start and speech stop
- decide whether to stay silent or barge in
- cancel its own speech when a human cuts in
- enter suppressed mode on hard stop commands
- wake only on explicit wake commands
- soft-yield with a short scripted line when someone says things like "let me finish"
- stream text and audio back to the frontend as it is generated
- keep short room memory so replies stay grounded in the latest exchange
- expose debug state for tuning during the demo

## Hackathon Build Strategy

If the question is "what should we actually ship during the hackathon," the answer is:

1. ship the current `experiment 4` realtime path first
2. keep the fast room-control logic deterministic
3. keep the investor reply short and interruption-specific
4. stream text into Kokoro immediately
5. add the DistilBERT gate only if there is enough time to integrate and test it safely

That is the pragmatic build order because the current runtime already proves the core demo behavior:

- listen
- decide
- interrupt
- speak
- get canceled
- wake back up

The DistilBERT gate improves efficiency and makes the semantic trigger path cleaner, but it is not the only thing making the demo work.

## Pipeline Overview

### Current runtime path

```mermaid
flowchart LR
    A[Room audio] --> B[Frame splitter + VAD]
    B --> C[STT adapter]
    C --> D[Partial words]
    D --> E[Fast control checks<br/>stop / wake / soft yield]
    C --> F[Committed transcript chunk]
    F --> G[Prompt builder]
    G --> H[Cerebras streaming LLM]
    H --> I[Streaming text chunker]
    I --> J[Kokoro ONNX TTS]
    J --> K[Opus audio deltas to frontend]
```

### Target trained-model path

```mermaid
flowchart LR
    A[Committed transcript chunk] --> B[Fast rules already handled]
    B --> C[Short transcript window]
    C --> D[DistilBERT interrupt gate]
    D -->|noop| E[Stay silent]
    D -->|interrupt above threshold| F[Cerebras short-form generation]
    F --> G[Streaming text chunker]
    G --> H[Kokoro ONNX TTS]
```

## 1. Smart VAD and Room Control

Today the raw VAD is intentionally cheap, but the overall control layer is "smart" because it combines:

- energy-based speech detection
- partial STT words
- interruptibility rules
- explicit room-control intent detection

In the current runtime:

- audio is processed at `24 kHz`
- frames are `1920` samples each, which is about `80 ms`
- speech starts when mean absolute frame energy crosses `0.003`
- speech ends after `6` silent frames, which is about `480 ms`

That gives a low-cost speech detector without waiting for full transcription.

The VAD is not working alone:

- every frame is also forwarded to the STT adapter immediately
- partial transcript words are inspected in realtime for `hard_stop`, `wake`, and `soft_yield`
- if the AI is already speaking and a new human speech segment starts, the server can cancel the active reply and emit `unmute.interrupted_by_vad`

This is what makes the VAD "smart" for the hackathon build. It is a cheap detector wrapped in stage-control logic, not a heavy neural VAD sitting on the hot path.

That is the right tradeoff for a demo:

- low compute
- low complexity
- good enough responsiveness
- easy to tune quickly on-site

## 2. Current Interruption Decision Flow

Once speech is committed into a transcript chunk, the current runtime does this:

1. Add the transcript turn into a short rolling room memory.
2. Mark that a semantic check is pending.
3. On the next poll tick, build a small prompt from:
   - the latest transcript
   - the last few room turns
   - the AI's last spoken line
   - the scene prompt
4. Call Cerebras with a very constrained contract:
   - return `.` to stay silent
   - otherwise return one short spoken line
5. If the model returns `.`, do nothing.
6. If the model returns text, start streaming it into TTS immediately.

This is already optimized for a hackathon-style interrupt engine rather than a full chatbot turn:

- the prompt is narrow and interruption-specific
- the model is asked for plain spoken text only
- `max_completion_tokens` is capped at `48`
- `reasoning_effort` is set to `low`

The default poll interval is also tied to a measured model startup number. The current benchmark in `experiment 4/latency_results.json` reports about `645.34 ms` average time to first non-empty streamed text delta, and the server uses that as the default semantic poll cadence unless overridden.

For the hackathon, that matters more than theoretical model quality. The user experience is dominated by whether the investor starts reacting quickly enough to feel present in the room.

## 3. Where the Trained DistilBERT Gate Fits

The trained gate in `training/distilbert_interrupt_gate` is designed to sit between transcript commit and the Cerebras call.

Planned serving order from `runtime_notes.md`:

1. Fast rules first:
   - `stop`
   - `wake`
   - direct address
2. Build a short transcript window.
3. Run the DistilBERT interrupt gate.
4. Only call Cerebras if the gate predicts `interrupt` above threshold.
5. After any semantic interruption, enforce a `1500 ms` cooldown before checking again.

This matters because the DistilBERT gate is much cheaper than a full generation call. Its job is not to write the line. Its job is to answer one question quickly:

- should Investor 1 interrupt right now, or not?

The current training setup is binary:

- positive labels: `interrupt`, `support_other_investor`
- negative label: `noop`

The richer reason labels stay available for later analysis or a future multiclass head:

- `false_premise`
- `contradiction`
- `impossible_mechanism`
- `unit_economics`
- `safety_risk`
- `legal_risk`
- `ethical_risk`
- `buzzword_abuse`
- `fraud_energy`
- `reinforcement`

## 4. DistilBERT Training Status

The repo already contains trained model artifacts and validation metrics.

Best visible run:

- model: `distilbert-base-uncased`
- artifact: `training/distilbert_interrupt_gate/generated/model_artifacts/chorecoin_4000_distilbert_v2`
- validation rows: `402`
- validation accuracy: `0.9652`
- validation precision: `0.9799`
- validation recall: `0.9799`
- validation F1: `0.9799`

For a hackathon build, those numbers are good enough to justify using the classifier as a front-door gate before the LLM path, as long as the integration does not destabilize the working demo.

There is also an offline probe script that scores rolling transcript windows and uses a default `0.5` threshold:

- `training/distilbert_interrupt_gate/scripts/probe_pitch_script.py`

So the intended runtime shape is already clear even if the live demo path is still prompt-gated today.

## 5. How Latency Is Optimized

The main latency optimizations are architectural, not cosmetic. That is exactly what you want in a hackathon build, because architectural wins survive rough demo conditions better than tiny tuning tricks.

### A. Fast rules stay outside the LLM

`stop`, `wake`, and soft-yield are handled from partial transcript text and local state. They do not wait for a semantic model call.

That means the most important stage-control actions are deterministic and fast.

### B. User interruption cancels active AI speech

If human speech starts while the AI is talking, the server can cancel the in-flight response. This prevents the AI from continuing to talk over the room.

There is one guardrail:

- the reply becomes interruptible after `3000 ms`

That small uninterruptible window avoids the AI chopping itself off instantly on tiny audio blips, while still keeping the system responsive to real human takeover.

### C. Silent decisions are cheap

The prompt contract allows the model to return exactly `.` for silence.

That saves the entire TTS path:

- no text chunking
- no Kokoro synthesis
- no audio upload back to the frontend

### D. The semantic poll interval is tuned to model startup

Instead of polling arbitrarily fast, the server uses a latency benchmark for first streamed output and aligns the semantic check cadence to that number. That reduces pointless work while keeping the system responsive.

### E. Scripted soft-yield avoids model round trips

For phrases like:

- "let me finish"
- "hold on"
- "wait"

the system can cancel the active reply and use a short prewritten line such as:

- `Okay, go on.`
- `Fine, continue.`
- `Alright, finish it.`

That is faster and more reliable than sending a fresh request to the LLM for every yield event.

### F. Stale generations are invalidated aggressively

The runtime increments a `generation_id` whenever speech is canceled or replaced. Any stale text or stale TTS work is dropped if its generation no longer matches the active one.

That keeps old audio from leaking through after an interruption.

## 6. How Response Streaming Into Kokoro Works

The response path is optimized so the system does not wait for the full sentence before speaking.

The steps are:

1. Cerebras streams text deltas.
2. The server appends them into a `StreamingChunker`.
3. As soon as the chunker sees a speakable clause, it emits a short text chunk.
4. That chunk is sent to Kokoro immediately.
5. Kokoro returns PCM audio.
6. PCM is packetized into Opus frames.
7. `response.audio.delta` events are pushed to the frontend while later text is still being generated.

This is the key optimization: text generation and speech synthesis overlap.

For the hackathon, this is one of the most important tricks in the whole system. Even if the full backend is not ultra-fast, overlapping generation and synthesis makes the investor feel much faster to the audience.

### Chunking policy

The chunker prefers natural spoken boundaries:

- first choice: sentence punctuation like `.`, `!`, `?`
- second choice: commas, semicolons, or colons once text is long enough
- fallback: split on the nearest space when the chunk gets too long

Default limits:

- soft chunk target: `80` characters
- hard chunk limit: `140` characters

That keeps Kokoro calls short, which reduces the wait before the first audible chunk starts playing.

### Why this helps

Without streaming, the system would wait for:

1. the full LLM response
2. then the full TTS synthesis
3. then audio playback

With the current pipeline, the frontend can start hearing the first clause while the model is still writing the second one.

That is exactly the behavior you want for a live investor interruption. The audience does not care whether the full backend turn finishes elegantly. They care that the AI starts pushing back fast.

## 7. Recommended Final Runtime Shape

The clean target architecture for Investor 1 is:

1. `Room audio -> energy VAD + STT`
2. `Partial words -> stop / wake / soft-yield / direct-address rules`
3. `Committed transcript window -> DistilBERT interrupt gate`
4. `If gate says noop -> stay silent`
5. `If gate says interrupt -> Cerebras generates one short investor line`
6. `Stream deltas into the chunker`
7. `Send each chunk into Kokoro immediately`
8. `Cancel instantly if the room takes the floor back`

That gives the system the right split of responsibilities:

- VAD and control rules handle the hot path
- DistilBERT filters semantic interruption candidates cheaply
- Cerebras is only used for the expensive final wording
- Kokoro starts speaking before the full sentence is finished

## 8. What To Actually Ship

For the hackathon, the recommended shipping plan is:

### Ship now

- current `experiment 4` realtime pipeline
- energy-based VAD plus STT-driven room control
- prompt-based `.` versus spoken interruption decision
- streamed text chunking into Kokoro
- cancel, suppress, wake, and soft-yield behavior

### Add if time allows

- DistilBERT gate before the Cerebras call
- semantic cooldown after successful interruptions
- better reason tagging for observability

### Do not overbuild

- do not chase perfect diarization
- do not chase perfect ASR
- do not turn this into a general chatbot
- do not put heavy model logic on the stop/wake hot path

If the demo reliably feels interruptive, cancelable, and fast, that is a successful hackathon build.

## 9. Practical Summary

For Investor 1, the voice stack is not just "speech in, speech out." It is a staged realtime pipeline built for live interruption:

- cheap VAD opens the door fast
- partial transcript rules keep control behavior immediate
- a trained DistilBERT gate can keep the LLM off the hot path most of the time
- interruption and cancel logic protect latency
- streaming chunk-by-chunk text into Kokoro makes the reply sound much faster than waiting for a whole response

For the hackathon, that is the right architecture. It behaves more like a stage-control system than a normal voice assistant, which is exactly what this demo needs.
