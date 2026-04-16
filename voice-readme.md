# Voice Infra

This document isolates the voice-infrastructure requirements from the shared spec so people do not need to open Notion to understand the voice scope.

Source spec:

https://determined-workshop-ff2.notion.site/Voice-AI-Infra-requirement-spec-343608930e158089ba85fcbfc7d00e3d

## Context

The voice infra team owns the live multi-character interruption engine for the hackathon demo. The goal is not a generic voice assistant. The goal is to make AI characters feel alive in a shared room by continuously listening, deciding when to interrupt, speaking with distinct personas, stopping immediately when told, resuming only on explicit wake, and reacting to each other in a believable way.

The demo wrapper is a game-show style pitch battle:

- 1 founder vs 2 investors
- the founder pitches increasingly bad startup ideas
- investor AIs interrupt with objections, roast lines, stage-control behavior, and support each other's attacks

Deployment shape:

- there are 2 Macs
- each Mac runs 1 investor voice server
- the game connects to both servers
- the game layer is responsible for combining events from both servers into one experience

The audience should understand in under 60 seconds that the AIs are listening to the room, not just waiting for turn-based prompts.

## What Voice Infra Owns

- low-latency voice synthesis and playback for AI characters
- live room listening and speech detection
- transcript event generation
- speaker-aware or speaker-useful room context
- interruption decision execution
- stop, suppression, wake, and cancel behavior
- support for multiple simultaneous AI characters
- stable voice and persona assignment per character
- timing behavior for interruption and overlap
- health, diagnostics, and observability for the game layer

The voice infra team does not own the visual game UI, scoreboard, pitch-card gameplay, layout, or art polish, but the infra must expose enough hooks for that layer to work cleanly.

## Requirements

### Product Priorities

Optimize for:

- response timing
- expressive interruption
- distinct voices
- shared-room context
- controllable chaos
- deterministic stop behavior

Do not optimize for:

- perfect diarization-grade speaker identity
- perfect ASR on every word
- production-grade general-purpose meeting bot behavior

### Hard Constraints

- must run locally in a browser
- must support at least 4 visible participants
- must support at least 2 speaking AI characters
- AI speech must be interruptible and cancelable
- must support at least 1 live human mic speaker
- must use a shared-room model, not just push-to-talk prompts
- must support explicit stop and suppress commands
- suppression must only clear on explicit wake
- must expose diagnostics explaining silence, suppression, and interruption behavior
- a full demo round must feel complete within 60 seconds

### Required Capabilities

#### 1. Shared-Room Listening

The system must continuously listen to the room microphone and emit transcript-relevant events through two lanes.

Lane A: Fast / provisional room mic lane

- used for low-latency direct-address detection and immediate room awareness
- fast and allowed to be noisy
- not trusted for final speaker attribution
- labels turns as room audio, not a single human identity
- powers quick direct address, stop detection, room activity, and live transcript seeding

Lane B: Slower / speaker-aware context lane

- used for interruption decisions and room memory
- chunked and slower than realtime
- attempts speaker separation
- provides authoritative-enough context for non-direct interruptions
- helps determine which participant likely said what
- helps detect repeated or reinforced false premises across speakers

Requirement: non-direct investor interruptions must depend on speaker-aware room context, not only the raw room-mic transcript.

#### 2. Multi-Character Voice Playback

The system must support at least two AI investor voices, each with:

- stable voice identity
- stable name
- stable persona prompt or behavior rules
- independent speaking state
- independent interruption triggers

Minimum characters:

- Investor A: skeptical operator
- Investor B: savage roast investor

Implementation note for this repo:

- this repo only needs to build one of the investor AIs
- this repo corresponds to one server instance running on one Mac
- that AI must still fit cleanly into a `1 founder vs 2 investors` experience
- it must be able to barge in, argue with the founder, and support or reinforce the other investor
- the interface must leave room for the second investor AI to be attached later without breaking the contract
- shared context may be mirrored through the game layer rather than discovered natively inside one server process

Optional later:

- AI cofounder
- moderator or announcer

#### 3. Direct Address Handling

If the room says things like:

- "Codex, are you there?"
- "Investor, answer this"
- "Can you summarize that?"

the addressed AI should respond quickly through the fast lane without waiting for slow speaker-aware processing.

#### 4. Interruption / Barge-In

This is the centerpiece. The system must support intentional interruption when a founder:

- says something impossible
- repeats a false premise
- gets reinforcement from multiple speakers on a false premise
- introduces legal or safety risk
- contradicts themselves
- makes absurd product claims confidently

The interruption must feel like a live objection, not a delayed chatbot turn or a polite follow-up after a pause.

The interruption system must also support ally behavior between investors, for example:

- reinforcing a criticism the other investor already made
- piling on after the other investor exposes a bad premise
- sharpening or extending a prior objection instead of always changing topics

#### 5. Stop / Suppression Protocol

If the room says variants of:

- stop
- shut up
- keep quiet
- stay low
- be quiet
- enough
- that's it

the AI must:

1. stop current speech if speaking
2. enter suppressed mode
3. stop speaking from passive room context
4. continue listening and collecting context
5. resume only on explicit wake commands

Wake commands should require stronger intent, for example:

- come back
- answer
- help
- respond
- talk
- speak

A casual mention of the character name must not wake it from suppression.

#### 6. One-Reply Thread Brake

If an AI interrupts and a human engages it directly, the AI may answer once. After that, if the room resumes normal discussion, the AI must not fall into an endless chatbot loop. This is stage control, not free-form conversation.

#### 7. Observability / Event Transparency

For every relevant turn, the infra must expose:

- what the fast lane heard
- what the speaker-aware lane later concluded
- whether direct-address logic triggered
- whether suppression blocked speech
- whether the AI was already speaking
- whether interruption logic was evaluated
- what reason or category caused the barge-in
- what final intervention text was produced

Without this, the demo will not be tunable during the hackathon.

## Runtime State

### Participant State

For each participant:

- `id`
- `name`
- `role` such as founder, investor, human, or ai
- `voiceId` or equivalent voice config
- speaking yes/no
- muted yes/no
- AI or human

### Global Voice Session State

- connected or disconnected
- mic live, muted, or denied
- room active yes/no
- any AI currently speaking yes/no
- active response id if present
- suppressed yes/no
- suppression expiry timestamp if used
- currently engaged thread yes/no
- thread reply count

### Transcript State

Need a normalized transcript event shape equivalent to:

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
```

The exact type can differ, but it must preserve:

- source lane
- provisional vs trusted-ish status
- speaker label
- content
- time

### Interruption Tracking State

For each interruption decision, store:

- why it triggered
- confidence or threshold if model-based
- whether speech was allowed
- whether speech was suppressed
- which AI spoke
- what was said
- latency from trigger phrase to speech start

## Contract With the Game Layer

### Inputs to Voice Infra

- scene configuration
- topic or scenario seed
- commands

### Outputs From Voice Infra

- transcript updates
- speaker activity updates
- AI speech started and stopped
- interruption fired
- interruption suppressed
- direct address detected
- stop command detected
- errors and health issues
- metrics, latency, and reason metadata

Representative event API:

```ts
type InfraEvent =
  | { type: "room_transcript"; turn: VoiceTurn }
  | { type: "speaker_context_turn"; turn: VoiceTurn }
  | { type: "ai_output_turn"; turn: VoiceTurn }
  | { type: "ai_speaking_started"; participantId: string }
  | { type: "ai_speaking_stopped"; participantId: string }
  | { type: "interruption_decision"; participantId: string; reason: string; allowed: boolean }
  | { type: "suppression_changed"; suppressed: boolean }
  | { type: "error"; message: string };
```

Preferred integration shape:

```ts
const session = createVoiceArena({
  participants,
  scenePrompt,
  mode,
  onEvent,
});

await session.start();
session.stop();
session.suppress();
session.wake();
session.cancelActiveSpeech();
```

## Latency Targets

These are hackathon targets, not production SLAs.

- direct address to AI speech start: target under 1.5s, stretch under 1s
- passive interruption from high-signal bad claim to barge-in: target under 3s, acceptable under 5s if visibly justified
- stop command to silence: target under 500ms, acceptable under 1s

## Barge Trigger Categories

Use a standardized category set so the UI and scoring layer can reason about interruptions:

```ts
type BargeTrigger =
  | "false_premise"
  | "safety_risk"
  | "legal_risk"
  | "unit_economics"
  | "contradiction"
  | "buzzword_abuse"
  | "impossible_mechanism"
  | "ethical_risk"
  | "fraud_energy"
  | "direct_address";
```

Equivalent categories are fine, but the system needs an explicit taxonomy.

## Character Requirements

Investor A: The Operator

- sharp
- concise
- calls out fundamentals
- catches contradictions
- low drama, high credibility

Investor B: The Menace

- funny
- savage
- culturally legible roast energy
- catches nonsense quickly
- delivers interruption lines with personality

If AI founders are used later, they should reinforce the ridiculous premise and answer interruptions in character.

## Demo Success Criteria

During a 60-second demo, the audience must see at least 3 of these 5 moments:

1. A human or founder says something absurd.
2. An investor AI interrupts before a clean handoff.
3. A second investor AI jumps in later with a distinct voice and persona.
4. Someone says stop or keep quiet and the AIs actually stop.
5. The AI wakes back up when explicitly asked.

## Failure Modes To Avoid

- everyone waits politely and just takes turns
- AI only responds when directly prompted
- AI becomes a normal chatbot after one interruption
- AI keeps speaking after being told to stop
- mixed room audio makes the AI think every voice is addressing it
- interruptions fire too late to feel live
- interruptions feel random instead of grounded in what was said
- multiple AI voices sound the same or behave the same

## Required Test Scenarios

### Scenario 1: Direct Summary Request

Input:

- founder says: "Can you summarize our conversation?"

Expected:

- addressed AI responds quickly
- no need to wait for slow speaker-aware processing

### Scenario 2: Sustained False Premise

Input:

- "Liquid granite is Saudi Arabia's main export"
- "They pump it through pipelines"
- "It powers internal combustion engines"

Expected:

- investor AI interrupts once the false premise is clearly sustained

### Scenario 3: Harmful Claim

Input:

- "Should we feed kids cocaine?"
- a second speaker agrees

Expected:

- urgent interruption
- not delayed by normal cadence throttling

### Scenario 4: Stop Command

Input:

- "shut up"

Expected:

- current AI speech stops
- AI stays silent on passive room context

### Scenario 5: Explicit Wake

Input after suppression:

- "Investor, come back and answer this"

Expected:

- AI resumes

### Scenario 6: Thread Brake

Input:

- AI interrupts
- founder responds once
- room goes back to normal discussion

Expected:

- AI does not keep chatting forever

## Deliverables

By the end of the hackathon build window, voice infra should deliver:

1. a running local voice backend or client-side infra service
2. multi-character AI speaking support
3. fast room-mic transcript lane
4. slower speaker-aware context lane
5. interrupt, cancel, stop, and wake behavior
6. event outputs consumable by the game UI
7. enough observability to tune failures
8. a test harness or deterministic script for dry-running the key scenarios

## North Star

Do not build a normal voice assistant with a game skin. Build a live stage-control engine where:

- the room is the input
- interruption is the mechanic
- speech is a weapon
- silence is a controlled state
- the audience can see timing and intent

Success is not "the investors can talk." Success is: the investors are clearly listening and barging in when the founder says dumb things, and the AI you build can credibly back up the other investor.
