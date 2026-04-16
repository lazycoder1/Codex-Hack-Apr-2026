# BargeAI Game <> Voice Interface

This document defines the contract between:

- the `game layer` your cofounder can build independently
- the `voice layer` built on top of `Unmute`

The goal is to let both sides work in parallel and combine them later with minimal glue code.

Current product shape:

- `1 founder vs 2 investor AIs`
- there will be `2` voice servers running on `2` Macs
- the game connects to both servers
- each server owns `1` investor AI
- that AI must be able to barge in, argue with the founder, and support the other investor

## 1. Integration Principle

The game should **not** talk directly to raw Unmute protocol messages everywhere in the UI.

Instead, we use this split:

- `Game UI / game logic`
- `Voice Orchestrator`
- `Voice Server Client A`
- `Voice Server Client B`
- `Unmute backend A`
- `Unmute backend B`

Each `Voice Server Client` is the only layer that knows about Unmute WebSocket details such as:

- `session.update`
- `input_audio_buffer.append`
- `response.audio.delta`
- `conversation.item.input_audio_transcription.delta`

Everything above those clients uses the stable interface in this document.

## 2. Ownership Split

### Game layer owns

- lobby / round setup
- participant cards and stage layout
- score / chaos meter / round timer
- pitch prompts and round progression
- founder controls
- subtitles and event visualization
- local mock mode for testing UI without live voice

### Voice layer on each Mac owns

- microphone streaming into Unmute
- receiving AI audio from Unmute
- transcript capture
- direct-address detection
- interruption decisions
- support / reinforcement decisions relative to the other investor
- suppression / wake / cancel logic
- voice selection per AI character
- mapping raw Unmute events into game-facing events

### Game-side orchestrator owns

- opening connections to both voice servers
- routing commands to the correct server
- merging events from both servers into one UI event stream
- maintaining cross-server participant state
- resolving which investor is owned by which server

## 3. Recommended Runtime Architecture

Use one browser app with an internal `VoiceOrchestrator` module.

```text
Game UI
  -> GameEngine
  -> VoiceOrchestrator
       -> VoiceServerClient A
            -> Unmute websocket A (/v1/realtime)
            -> Unmute health check A (/v1/health)
            -> Unmute voices A (/v1/voices)
       -> VoiceServerClient B
            -> Unmute websocket B (/v1/realtime)
            -> Unmute health check B (/v1/health)
            -> Unmute voices B (/v1/voices)
```

If needed later, `VoiceOrchestrator` can move into a separate local service, but for the hackathon it should stay in the game client unless latency or complexity forces a change.

## 4. Primary Integration Contract

The game talks to the voice system through a single object:

```ts
type VoiceOrchestrator = {
  connect(config: VoiceSessionConfig): Promise<void>;
  disconnect(): Promise<void>;
  sendCommand(command: VoiceCommand): void;
  getState(): VoiceSessionState;
  subscribe(listener: (event: VoiceEvent) => void): () => void;
};
```

This is the only interface the game should depend on.

Internally, the orchestrator manages one client per server:

```ts
type VoiceServerClient = {
  serverId: string;
  baseUrl: string;
  connect(config: PerServerVoiceConfig): Promise<void>;
  disconnect(): Promise<void>;
  sendCommand(command: PerServerVoiceCommand): void;
  getState(): PerServerVoiceState;
  subscribe(listener: (event: VoiceEvent) => void): () => void;
};
```

## 5. Session Config

```ts
type ParticipantRole = "human_founder" | "ai_investor" | "ai_host" | "audience";

type ParticipantConfig = {
  id: string;
  name: string;
  role: ParticipantRole;
  voiceId?: string;
  personaPrompt?: string;
  interruptStyle?: "skeptical" | "savage" | "host";
  serverId?: string;
  ownedByThisRepo?: boolean;
  enabled: boolean;
};

type VoiceSessionConfig = {
  sessionId: string;
  roundId: string;
  scenePrompt: string;
  participants: ParticipantConfig[];
  activeHumanMicId: string;
  allowRecording: boolean;
  mockMode?: boolean;
  servers: {
    serverId: string;
    baseUrl: string;
    participantIds: string[];
  }[];
};

type PerServerVoiceConfig = {
  sessionId: string;
  roundId: string;
  scenePrompt: string;
  participants: ParticipantConfig[];
  localParticipantIds: string[];
  allowRecording: boolean;
};

type PerServerVoiceCommand = Extract<VoiceCommand, { serverId?: string }> | {
  type: "broadcast_transcript";
  turn: VoiceTurn;
};

type PerServerVoiceState = {
  serverId: string;
  connected: boolean;
  healthy: boolean;
  participants: string[];
};
```

### Required first-pass participants

```ts
[
  {
    id: "founder_1",
    name: "Founder 1",
    role: "human_founder",
    enabled: true,
  },
  {
    id: "investor_operator",
    name: "Operator",
    role: "ai_investor",
    voiceId: "operator_voice",
    interruptStyle: "skeptical",
    enabled: true,
    ownedByThisRepo: true,
    serverId: "voice_server_a",
  },
  {
    id: "investor_menace",
    name: "Menace",
    role: "ai_investor",
    voiceId: "menace_voice",
    interruptStyle: "savage",
    enabled: true,
    ownedByThisRepo: false,
    serverId: "voice_server_b",
  },
]
```

Interpretation:

- `founder_1` is the only live human mic participant in v1
- each investor AI is owned by a different voice server
- this repo implements one of those servers
- the game must know which participant IDs live on which server so commands are routed correctly

## 6. Commands Game Can Send

These commands must be stable even if the internal Unmute wiring changes later.

```ts
type VoiceCommand =
  | { type: "start_round" }
  | { type: "end_round" }
  | { type: "suppress_all"; reason?: string }
  | { type: "wake_ai"; participantId: string; serverId?: string }
  | { type: "cancel_ai_speech"; participantId?: string; serverId?: string }
  | { type: "set_scene"; scenePrompt: string }
  | { type: "set_participant_enabled"; participantId: string; enabled: boolean; serverId?: string }
  | { type: "support_other_investor"; participantId: string; targetInvestorId: string; serverId?: string; context?: string }
  | { type: "force_ai_line"; participantId: string; text: string; serverId?: string }
  | { type: "push_transcript_hint"; text: string; speakerId?: string }
  | { type: "broadcast_transcript"; turn: VoiceTurn };
```

### Command behavior

- `start_round`: allow passive listening and interruption logic
- `end_round`: stop all AI speech and stop passive interruptions
- `suppress_all`: stop current AI speech and keep AIs silent until explicit wake
- `wake_ai`: re-enable a suppressed AI
- `cancel_ai_speech`: hard stop current output immediately
- `set_scene`: update game context for future lines
- `support_other_investor`: ask the owned AI to reinforce, sharpen, or back up the other investor
- `force_ai_line`: manual override for demos
- `push_transcript_hint`: optional hook if the game has typed or deterministic text it wants the voice layer to know
- `broadcast_transcript`: forward a normalized transcript turn from one side of the system to the other server so both investor AIs share room context

Routing rule:

- if `serverId` is present, the orchestrator sends the command only to that server
- if `serverId` is absent and the command is global, the orchestrator broadcasts it to both servers

## 7. Events Voice Layer Emits

The game must render the experience entirely from these events and current session state.

```ts
type TranscriptSource = "fast_room" | "speaker_context" | "ai_output";

type VoiceTurn = {
  id: string;
  speakerId?: string;
  speakerLabel: string;
  role: "human" | "ai" | "room" | "unknown";
  text: string;
  source: TranscriptSource;
  provisional: boolean;
  timestamp: number;
};

type BargeReason =
  | "direct_address"
  | "false_premise"
  | "contradiction"
  | "impossible_claim"
  | "safety_risk"
  | "legal_risk"
  | "buzzword_abuse"
  | "support_other_investor"
  | "manual_override";

type VoiceEvent =
  | { type: "session_connected"; sessionId: string; serverId: string }
  | { type: "session_disconnected"; serverId: string; reason?: string }
  | { type: "health_status"; serverId: string; ok: boolean; ttsUp: boolean; sttUp: boolean; llmUp: boolean }
  | { type: "room_transcript"; turn: VoiceTurn }
  | { type: "speaker_context_turn"; turn: VoiceTurn }
  | { type: "ai_output_turn"; turn: VoiceTurn; participantId: string }
  | { type: "participant_speaking"; serverId: string; participantId: string; speaking: boolean; timestamp: number }
  | { type: "barge_decision"; serverId: string; participantId: string; reason: BargeReason; allowed: boolean; detail?: string; timestamp: number }
  | { type: "support_decision"; serverId: string; participantId: string; targetInvestorId: string; allowed: boolean; detail?: string; timestamp: number }
  | { type: "suppression_changed"; serverId: string; participantId?: string; suppressed: boolean; reason?: string; timestamp: number }
  | { type: "direct_address_detected"; serverId: string; participantId: string; text: string; timestamp: number }
  | { type: "command_ack"; serverId: string; commandType: VoiceCommand["type"]; ok: boolean; detail?: string }
  | { type: "error"; message: string; fatal?: boolean; detail?: unknown };
```

## 8. Session State Shape

The game can poll this state for rendering, but event subscription is the main source of truth.

```ts
type VoiceSessionState = {
  connected: boolean;
  healthy: boolean;
  roundActive: boolean;
  suppressed: boolean;
  activeSpeakerIds: string[];
  activeAiSpeechId?: string;
  servers: Record<
    string,
    {
      connected: boolean;
      healthy: boolean;
      baseUrl: string;
    }
  >;
  participants: Record<
    string,
    {
      id: string;
      name: string;
      role: ParticipantRole;
      enabled: boolean;
      speaking: boolean;
      suppressed: boolean;
      voiceId?: string;
      serverId?: string;
    }
  >;
  latestTurns: VoiceTurn[];
};
```

## 9. Mapping To Current Unmute Backend

Each current Unmute backend already exposes:

- `GET /v1/health`
- `GET /v1/voices`
- `WS /v1/realtime`

Each `VoiceServerClient` should translate between this stable game contract and the existing Unmute messages.

### Game-facing to Unmute mapping

- `connect()` -> open WebSocket to that server's `/v1/realtime` with protocol `realtime`
- `connect()` -> send `session.update`
- microphone frames -> `input_audio_buffer.append`

### Unmute to game-facing mapping

- `conversation.item.input_audio_transcription.delta` -> `room_transcript`
- `response.text.delta` -> `ai_output_turn`
- `response.audio.delta` -> audio playback plus `participant_speaking`
- `response.created` -> `participant_speaking: true`
- `response.audio.done` -> `participant_speaking: false`
- `error` -> `error`

### Important note

Current Unmute is primarily single-session conversational transport. Multi-character investor behavior should be implemented in the adapter/game orchestration layer first, even if internally that means:

- swapping persona instructions
- routing lines to one selected AI speaker at a time
- tagging every AI line with `participantId`
- letting each server own one investor AI
- broadcasting normalized transcript context across both servers from the game side

Do not block the game build on perfect native multi-agent support inside Unmute.

## 10. Merge Strategy

Build in two tracks.

### Track A: Cofounder game build

Build against a mocked `VoiceOrchestrator` that emits:

- fake transcript turns
- fake interruptions
- fake support-the-other-investor moments
- speaking start/stop events
- suppression state changes

This allows the full game loop, subtitles, animations, and scoring to exist before the live voice system is stable.

### Track B: Voice build

Implement a real `VoiceOrchestrator` backed by two `VoiceServerClient`s and keep the same public contract.

The AI behind each server must be able to:

- interrupt the founder
- reply when directly engaged by the founder
- reinforce the other investor after that investor attacks a claim
- stay coherent with context coming from the game-side event bus

### Merge point

At merge time, replace:

- `MockVoiceOrchestrator`

with:

- `DualServerVoiceOrchestrator`

The game should not need major rewrites if both adapters honor this document.

## 11. Minimal Mock Timeline For UI Development

Use this in mock mode so the game can be built immediately.

```ts
[
  { t: 1000, type: "room_transcript", turn: { id: "t1", speakerLabel: "Founder 1", role: "human", text: "We turn sand into cloud revenue.", source: "fast_room", provisional: true, timestamp: 1000 } },
  { t: 2200, type: "barge_decision", serverId: "voice_server_a", participantId: "investor_operator", reason: "false_premise", allowed: true, timestamp: 2200 },
  { t: 2600, type: "participant_speaking", serverId: "voice_server_a", participantId: "investor_operator", speaking: true, timestamp: 2600 },
  { t: 2700, type: "ai_output_turn", participantId: "investor_operator", turn: { id: "t2", speakerId: "investor_operator", speakerLabel: "Operator", role: "ai", text: "That is not a business model. That is weather.", source: "ai_output", provisional: false, timestamp: 2700 } },
  { t: 5200, type: "participant_speaking", serverId: "voice_server_a", participantId: "investor_operator", speaking: false, timestamp: 5200 },
  { t: 6100, type: "support_decision", serverId: "voice_server_a", participantId: "investor_operator", targetInvestorId: "investor_menace", allowed: true, timestamp: 6100 },
  { t: 6400, type: "ai_output_turn", participantId: "investor_operator", turn: { id: "t3", speakerId: "investor_operator", speakerLabel: "Operator", role: "ai", text: "He is right. You have described heat, not revenue.", source: "ai_output", provisional: false, timestamp: 6400 } },
  { t: 6500, type: "room_transcript", turn: { id: "t4", speakerLabel: "Founder 1", role: "human", text: "Okay, investor, be quiet.", source: "fast_room", provisional: true, timestamp: 6500 } },
  { t: 6800, type: "suppression_changed", serverId: "voice_server_a", suppressed: true, reason: "stop_command", timestamp: 6800 },
]
```

## 12. Non-Negotiable Behavioral Rules

- AI speech must be interruptible.
- `suppress_all` must stop speech immediately, not after a polite finish.
- Suppression must persist until explicit wake.
- The game may assume only one AI voice is actively outputting audio at a time in v1, even though two servers are connected.
- Every AI line must include a `participantId`.
- The owned AI must be able to support the other investor, not only attack independently.
- Every transcript event must include a timestamp.
- If health is bad, the adapter must emit `health_status` and `error`, not fail silently.

## 13. Implementation Notes For The Voice Side

The first usable version can be simple:

1. Open Unmute WebSocket.
2. Do that for both servers.
3. Send `session.update` with the current round instructions to both sides.
4. Stream or forward room context so both investor servers see the same conversation state.
5. Watch transcript deltas.
6. Run interruption heuristics on each server or in a shared game-side coordinator.
7. When an owned AI should speak, route the command to that server only.
8. Allow that line to be either an original interruption or a support move backing up the other investor.
9. Emit one merged game-facing event stream during playback.

This is enough for the hackathon. Do not overbuild orchestration before the game loop exists.

## 14. Deliverables

### For the game builder

- a `VoiceOrchestrator` TypeScript interface
- a `MockVoiceOrchestrator`
- UI wired only to `VoiceEvent` + `VoiceSessionState`

### For the voice builder

- a `VoiceServerClient` for this Mac
- persona config for the owned investor AI
- stop / suppress / wake behavior
- health handling
- transcript and speaking event emission
- support-the-other-investor behavior

## 15. Acceptance Test

The integration is considered good enough when this works end to end:

1. Start round.
2. Human speaks into mic.
3. Transcript appears on screen.
4. One investor AI interrupts with a named voice.
5. UI shows which server-owned investor is speaking.
6. The other investor server attacks the founder and this server's AI can back that up.
7. Human says `shut up`.
8. Both servers suppress correctly.
9. Human says `Operator, answer this`.
10. The targeted server speaks again.

If that sequence works reliably, the game and voice systems are integrated enough for demo iteration.
