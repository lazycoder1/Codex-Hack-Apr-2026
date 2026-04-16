from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import msgpack
import numpy as np
import sphn
import websockets

from audio_pipeline import StreamingChunker
from detectors import DetectorConfig, detect_fast_lane_controls, normalize_text
from models import (
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VOICE,
    ENERGY_THRESHOLD,
    FRAME_SIZE,
    SAMPLE_RATE,
    SILENCE_FRAMES_TO_COMMIT,
    STT_WS_URL,
    VoiceState,
    VoiceTurn,
    instructions_to_text,
    make_error,
    make_event,
    resolve_requested_voice,
)
from prompting import InvestorPersona, build_generation_messages, build_style_profile

WAKE_TERMS = ("answer", "respond", "talk", "speak", "help", "come back", "wake up")
SEMANTIC_REASON_KEYWORDS: dict[str, tuple[str, ...]] = {
    "false_premise": (
        "liquid granite",
        "that is not true",
        "main export",
        "false premise",
        "they pump it",
    ),
    "contradiction": (
        "but you just said",
        "earlier you said",
        "you said earlier",
        "contradiction",
        "that contradicts",
    ),
    "impossible_mechanism": (
        "free energy",
        "teleport",
        "instant",
        "overnight",
        "infinite",
        "magic",
        "impossible",
    ),
    "unit_economics": (
        "margin",
        "burn",
        "loss",
        "losses",
        "cac",
        "ltv",
        "profit",
        "revenue",
        "unit economics",
    ),
    "safety_risk": (
        "cocaine",
        "unsafe",
        "dangerous",
        "harm",
        "weapon",
        "exploit",
        "abuse",
    ),
    "legal_risk": (
        "illegal",
        "lawsuit",
        "regulation",
        "compliance",
        "sec",
        "ftc",
        "tax fraud",
    ),
    "ethical_risk": (
        "unethical",
        "deceptive",
        "mislead",
        "manipulate",
        "surveillance",
    ),
    "buzzword_abuse": (
        "synergy",
        "blockchain",
        "web3",
        "revolutionary",
        "ai powered",
        "game changer",
    ),
    "fraud_energy": (
        "ponzi",
        "scam",
        "fraud",
        "vaporware",
        "fake it till",
    ),
}


def _contains_explicit_wake(text: str) -> bool:
    normalized = normalize_text(text)
    return any(term in normalized for term in WAKE_TERMS)


def _semantic_reason(text: str) -> str | None:
    normalized = normalize_text(text)
    for reason, phrases in SEMANTIC_REASON_KEYWORDS.items():
        if any(phrase in normalized for phrase in phrases):
            return reason
    return None


class STTProxy:
    def __init__(
        self,
        on_word: Callable[[str, float, str], Awaitable[None]],
    ) -> None:
        self.websocket: websockets.ClientConnection | None = None
        self.reader_task: asyncio.Task[None] | None = None
        self.word_buffer: list[str] = []
        self.marker_futures: dict[int, asyncio.Future[str]] = {}
        self.on_word = on_word

    async def connect(self) -> None:
        self.websocket = await websockets.connect(STT_WS_URL)
        ready_packet = await self.websocket.recv()
        ready = msgpack.unpackb(ready_packet)
        if ready.get("type") != "Ready":
            raise RuntimeError(f"Unexpected STT ready packet: {ready}")
        self.reader_task = asyncio.create_task(self._reader_loop())

    async def close(self) -> None:
        if self.reader_task is not None:
            self.reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.reader_task
        if self.websocket is not None:
            await self.websocket.close()

    async def send_pcm(self, pcm: np.ndarray) -> None:
        if self.websocket is None:
            raise RuntimeError("STT websocket not connected")
        payload = msgpack.packb(
            {"type": "Audio", "pcm": pcm.astype(np.float32).tolist()},
            use_bin_type=True,
            use_single_float=True,
        )
        await self.websocket.send(payload)

    async def flush(self, marker_id: int) -> str:
        if self.websocket is None:
            raise RuntimeError("STT websocket not connected")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()
        self.marker_futures[marker_id] = future
        payload = msgpack.packb({"type": "Marker", "id": marker_id}, use_bin_type=True)
        await self.websocket.send(payload)
        return await future

    async def _reader_loop(self) -> None:
        assert self.websocket is not None
        try:
            async for message in self.websocket:
                data = msgpack.unpackb(message)
                msg_type = data.get("type")
                if msg_type == "Word":
                    text = str(data.get("text", ""))
                    self.word_buffer.append(text)
                    await self.on_word(
                        text,
                        float(data.get("start_time", 0.0)),
                        "".join(self.word_buffer).strip(),
                    )
                elif msg_type == "Marker":
                    marker_id = int(data.get("id", 0))
                    future = self.marker_futures.pop(marker_id, None)
                    if future is not None and not future.done():
                        text = "".join(self.word_buffer).strip()
                        self.word_buffer.clear()
                        future.set_result(text)
        except asyncio.CancelledError:
            raise
        except websockets.ConnectionClosed:
            return


@dataclass(slots=True)
class SessionResources:
    server_id: str
    ollama_client: Any
    kokoro: Any
    default_voice: str = DEFAULT_VOICE
    model: str = DEFAULT_MODEL


class RealtimeVoiceSession:
    def __init__(self, websocket: Any, resources: SessionResources) -> None:
        self.websocket = websocket
        self.resources = resources

        self.voice_requested = resources.default_voice
        self.voice_resolved = resources.default_voice
        self.allow_recording = False
        self.instructions_payload: Any = {"type": "smalltalk", "language": "en"}
        self.instructions_text = DEFAULT_SYSTEM_PROMPT
        self.scene_prompt = ""
        self.persona = self._build_persona()

        self.state = VoiceState.LISTENING
        self.speech_epoch = 0
        self.thread_brake = False
        self.active_speech_id: str | None = None
        self.last_reason: str | None = None

        self.session_id: str | None = None
        self.participant_id: str | None = None

        self.chat_history: list[dict[str, str]] = []
        self.room_turns: list[VoiceTurn] = []

        self.opus_reader = sphn.OpusStreamReader(SAMPLE_RATE)
        self.input_remainder = np.array([], dtype=np.float32)
        self.speech_active = False
        self.silence_frames = 0
        self.marker_counter = 0
        self.partial_text = ""
        self.partial_direct_address = False
        self.last_stop_match: str | None = None
        self.last_wake_match: str | None = None

        self.response_task: asyncio.Task[None] | None = None
        self.generation_id = 0
        self.started_at = time.monotonic()

        self.detector_config = DetectorConfig(
            names=(self.persona.display_name.lower(),),
            aliases=("investor", "operator", "menace", "wonderful"),
        )
        self.stt = STTProxy(self._on_word)

    async def start(self) -> None:
        await self.stt.connect()
        await self._emit_debug()

    async def close(self) -> None:
        await self._cancel_response("session_close")
        await self.stt.close()

    async def handle_client_event(self, raw_text: str) -> None:
        payload = json.loads(raw_text)
        event_type = payload.get("type")

        if event_type == "session.update":
            await self._handle_session_update(payload.get("session", {}))
            return
        if event_type == "input_audio_buffer.append":
            await self.handle_input_audio(str(payload.get("audio", "")))
            return
        if event_type == "session.start":
            self.session_id = payload.get("sessionId") or payload.get("session_id")
            self.participant_id = payload.get("participantId") or payload.get("participant_id")
            self.scene_prompt = str(payload.get("scenePrompt") or payload.get("scene_prompt") or "")
            self.thread_brake = False
            self.state = VoiceState.LISTENING
            self.last_reason = "session.start"
            await self._emit_debug()
            return
        if event_type == "session.stop":
            await self._apply_stop("session.stop")
            return
        if event_type == "voice.suppress":
            await self._apply_stop(str(payload.get("reason") or "voice.suppress"))
            return
        if event_type == "voice.wake":
            await self._apply_wake(str(payload.get("reason") or "voice.wake"))
            return
        if event_type == "voice.cancel_active_speech":
            await self._cancel_response(str(payload.get("reason") or "voice.cancel_active_speech"))
            return
        if event_type == "scene.update":
            self.scene_prompt = str(payload.get("scenePrompt") or payload.get("scene_prompt") or "")
            self.thread_brake = False
            self.last_reason = "scene.update"
            await self._emit_debug()
            return
        if event_type == "context.push_turn":
            turn_payload = payload.get("turn", {})
            text = str(turn_payload.get("text", "")).strip()
            if not text:
                return
            turn = VoiceTurn(
                id=str(turn_payload.get("id") or uuid.uuid4().hex),
                speaker_label=str(
                    turn_payload.get("speakerLabel")
                    or turn_payload.get("speaker_label")
                    or "Room"
                ),
                speaker_id=turn_payload.get("speakerId") or turn_payload.get("speaker_id"),
                role=str(turn_payload.get("role") or "room"),
                text=text,
                source=str(turn_payload.get("source") or "speaker_context"),
                provisional=bool(turn_payload.get("provisional", False)),
                timestamp=float(turn_payload.get("timestamp", time.time())),
            )
            await self._evaluate_turn(turn)
            return
        if event_type == "audio.append":
            await self._handle_pcm16_audio(
                str(payload.get("pcm16leBase64") or payload.get("pcm16le_base64") or ""),
                int(payload.get("sampleRate") or payload.get("sample_rate") or SAMPLE_RATE),
            )
            return

    async def _handle_session_update(self, session: dict[str, Any]) -> None:
        self.voice_requested = str(session.get("voice") or self.resources.default_voice)
        self.voice_resolved = resolve_requested_voice(self.voice_requested)
        self.allow_recording = bool(session.get("allow_recording", False))
        self.instructions_payload = session.get("instructions")
        self.instructions_text = instructions_to_text(self.instructions_payload)
        self.scene_prompt = self.scene_prompt or self.instructions_text
        self.persona = self._build_persona()
        self.detector_config = DetectorConfig(
            names=(self.persona.display_name.lower(),),
            aliases=("investor", "operator", "menace", "wonderful"),
        )
        await self.send_event(
            make_event(
                "session.updated",
                session={
                    "instructions": self.instructions_payload,
                    "voice": self.voice_requested,
                    "allow_recording": self.allow_recording,
                },
            )
        )
        await self._emit_debug()

    async def handle_input_audio(self, audio_b64: str) -> None:
        if not audio_b64:
            return
        opus_bytes = base64.b64decode(audio_b64)
        pcm = self.opus_reader.append_bytes(opus_bytes)
        if pcm.size == 0:
            return

        pcm = np.concatenate([self.input_remainder, pcm.astype(np.float32)])
        while len(pcm) >= FRAME_SIZE:
            frame = pcm[:FRAME_SIZE]
            pcm = pcm[FRAME_SIZE:]
            await self._process_frame(frame)
        self.input_remainder = pcm

    async def _handle_pcm16_audio(self, pcm16_b64: str, sample_rate: int) -> None:
        if not pcm16_b64:
            return
        raw = base64.b64decode(pcm16_b64)
        pcm16 = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != SAMPLE_RATE:
            raise RuntimeError(
                f"audio.append sample rate mismatch: expected {SAMPLE_RATE}, got {sample_rate}"
            )
        pcm = np.concatenate([self.input_remainder, pcm16])
        while len(pcm) >= FRAME_SIZE:
            frame = pcm[:FRAME_SIZE]
            pcm = pcm[FRAME_SIZE:]
            await self._process_frame(frame)
        self.input_remainder = pcm

    async def _process_frame(self, frame: np.ndarray) -> None:
        energy = float(np.mean(np.abs(frame))) if frame.size else 0.0
        if energy >= ENERGY_THRESHOLD:
            if not self.speech_active:
                self.speech_active = True
                self.silence_frames = 0
                if self.response_task is not None and not self.response_task.done():
                    await self._cancel_response("user_speaking")
                    await self.send_event(make_event("unmute.interrupted_by_vad"))
                await self.send_event(make_event("input_audio_buffer.speech_started"))
            else:
                self.silence_frames = 0
        elif self.speech_active:
            self.silence_frames += 1
            if self.silence_frames >= SILENCE_FRAMES_TO_COMMIT:
                self.speech_active = False
                self.silence_frames = 0
                await self.send_event(make_event("input_audio_buffer.speech_stopped"))
                self.marker_counter += 1
                transcript = await self.stt.flush(self.marker_counter)
                self.partial_text = ""
                self.partial_direct_address = False
                self.last_stop_match = None
                self.last_wake_match = None
                if transcript:
                    turn = VoiceTurn(
                        id=uuid.uuid4().hex,
                        speaker_label="Room",
                        text=transcript,
                        source="speaker_context",
                        provisional=False,
                        timestamp=time.time(),
                    )
                    await self._evaluate_turn(turn)
        await self.stt.send_pcm(frame)

    async def _on_word(self, delta: str, start_time: float, partial_text: str) -> None:
        self.partial_text = partial_text
        await self.send_event(
            make_event(
                "conversation.item.input_audio_transcription.delta",
                delta=delta,
                start_time=start_time,
            )
        )

        detections = detect_fast_lane_controls(partial_text, config=self.detector_config)
        if detections.stop is not None and detections.stop.matched_text != self.last_stop_match:
            self.last_stop_match = detections.stop.matched_text
            await self._apply_stop("fast_lane_stop")
            return

        if self.state == VoiceState.SUPPRESSED:
            wake_match = detections.wake.matched_text if detections.wake is not None else None
            if wake_match is None and _contains_explicit_wake(partial_text):
                wake_match = "explicit_wake"
            if wake_match is not None and wake_match != self.last_wake_match:
                self.last_wake_match = wake_match
                await self._apply_wake("fast_lane_wake")

        if detections.direct_address is not None:
            self.partial_direct_address = True

    async def _evaluate_turn(self, turn: VoiceTurn) -> None:
        self.room_turns.append(turn)
        if turn.role != "ai":
            self.chat_history.append({"role": "user", "content": turn.text})

        detections = detect_fast_lane_controls(turn.text, config=self.detector_config)
        if detections.stop is not None:
            await self._apply_stop("turn_stop")
            await self._emit_debug()
            return

        if self.state == VoiceState.SUPPRESSED:
            if detections.wake is not None or _contains_explicit_wake(turn.text):
                await self._apply_wake("turn_wake")
            else:
                await self._emit_debug()
                return

        trigger_reason: str | None = None
        if detections.direct_address is not None or self.partial_direct_address:
            trigger_reason = "direct_address"
        else:
            trigger_reason = _semantic_reason(turn.text)

        if trigger_reason is None:
            await self._emit_debug()
            return

        if self.thread_brake and trigger_reason != "direct_address":
            self.last_reason = f"blocked:{trigger_reason}"
            await self._emit_debug()
            return

        await self._start_generation(trigger_reason, turn)

    async def _start_generation(self, reason: str, turn: VoiceTurn) -> None:
        if self.response_task is not None and not self.response_task.done():
            await self._cancel_response(f"replacement:{reason}")

        self.generation_id += 1
        self.speech_epoch += 1
        generation_id = self.generation_id
        self.active_speech_id = uuid.uuid4().hex
        self.state = VoiceState.SPEAKING
        self.last_reason = reason
        if reason == "direct_address":
            self.thread_brake = True
        self.response_task = asyncio.create_task(
            self._generate_and_stream_response(generation_id, reason, turn)
        )
        await self._emit_debug()

    async def _generate_and_stream_response(
        self,
        generation_id: int,
        reason: str,
        turn: VoiceTurn,
    ) -> None:
        response = {
            "object": "realtime.response",
            "status": "in_progress",
            "voice": self.voice_requested,
            "chat_history": self.chat_history,
        }
        await self.send_event(make_event("response.created", response=response))

        assistant_parts: list[str] = []
        chunker = StreamingChunker()
        opus_writer = sphn.OpusStreamWriter(SAMPLE_RATE)

        try:
            messages = build_generation_messages(
                self.persona,
                scene_prompt=self.scene_prompt,
                trigger_reason=reason,
                transcript_window=self.room_turns[-5:],
            )
            stream = await self.resources.ollama_client.chat(
                model=self.resources.model,
                messages=messages,
                stream=True,
            )
            async for chunk in stream:
                if generation_id != self.generation_id:
                    return
                token_text = str(chunk.message.content or "")
                if not token_text:
                    continue
                assistant_parts.append(token_text)
                for speakable_chunk in chunker.add(token_text):
                    await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)

            for speakable_chunk in chunker.flush():
                await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)

            assistant_text = "".join(assistant_parts).strip()
            if generation_id == self.generation_id and assistant_text:
                self.chat_history.append({"role": "assistant", "content": assistant_text})
                self.room_turns.append(
                    VoiceTurn(
                        id=uuid.uuid4().hex,
                        speaker_label=self.persona.display_name,
                        text=assistant_text,
                        source="ai_output",
                        provisional=False,
                        timestamp=time.time(),
                        role="ai",
                    )
                )
                await self.send_event(make_event("response.text.done", text=assistant_text))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.send_event(make_error(f"generation failed: {exc}"))
        finally:
            if generation_id == self.generation_id:
                await self.send_event(make_event("response.audio.done"))
                self.active_speech_id = None
                if self.state != VoiceState.SUPPRESSED:
                    self.state = VoiceState.LISTENING
                await self._emit_debug()

    async def _send_tts_chunk(
        self,
        generation_id: int,
        text: str,
        opus_writer: sphn.OpusStreamWriter,
    ) -> None:
        clean = text.strip()
        if not clean or generation_id != self.generation_id:
            return

        await self.send_event(make_event("response.text.delta", delta=clean))
        samples, sample_rate = await asyncio.to_thread(self._synthesize_text, clean)
        if generation_id != self.generation_id:
            return
        pcm = np.asarray(samples, dtype=np.float32)
        if sample_rate != SAMPLE_RATE:
            raise RuntimeError(
                f"Kokoro returned unexpected sample rate {sample_rate}, expected {SAMPLE_RATE}"
            )

        for start in range(0, len(pcm), FRAME_SIZE):
            if generation_id != self.generation_id:
                return
            frame = pcm[start : start + FRAME_SIZE]
            if len(frame) < FRAME_SIZE:
                frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))
            opus_bytes = await asyncio.to_thread(opus_writer.append_pcm, frame)
            if opus_bytes:
                await self.send_event(
                    make_event(
                        "response.audio.delta",
                        delta=base64.b64encode(opus_bytes).decode("utf-8"),
                    )
                )

    def _synthesize_text(self, text: str) -> tuple[Any, int]:
        try:
            return self.resources.kokoro.create(
                text,
                voice=self.voice_resolved,
                speed=1.0,
                lang="en-us",
            )
        except Exception:
            return self.resources.kokoro.create(
                text,
                voice=self.resources.default_voice,
                speed=1.0,
                lang="en-us",
            )

    async def _cancel_response(self, reason: str) -> None:
        self.generation_id += 1
        self.speech_epoch += 1
        self.last_reason = reason
        previous_task = self.response_task
        self.response_task = None
        self.active_speech_id = None

        if previous_task is not None and not previous_task.done():
            self.state = VoiceState.CANCELING
            previous_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await previous_task
            await self.send_event(make_event("response.audio.done"))

        if self.state != VoiceState.SUPPRESSED:
            self.state = VoiceState.LISTENING
        await self._emit_debug()

    async def _apply_stop(self, reason: str) -> None:
        await self._cancel_response(reason)
        self.state = VoiceState.SUPPRESSED
        self.thread_brake = False
        self.last_reason = reason
        await self._emit_debug()

    async def _apply_wake(self, reason: str) -> None:
        self.state = VoiceState.LISTENING
        self.thread_brake = False
        self.last_reason = reason
        self.speech_epoch += 1
        await self._emit_debug()

    def _build_persona(self) -> InvestorPersona:
        persona_name = os.environ.get("EXPERIMENT3_PERSONA_NAME", "Investor")
        archetype = os.environ.get(
            "EXPERIMENT3_PERSONA_ARCHETYPE",
            "skeptical TV investor",
        )
        tone = os.environ.get(
            "EXPERIMENT3_PERSONA_TONE",
            "sharp, concise, and confrontation-ready",
        )
        inspiration = os.environ.get("EXPERIMENT3_PERSONA_INSPIRATION")
        extra_rules = []
        if self.instructions_text and self.instructions_text != DEFAULT_SYSTEM_PROMPT:
            extra_rules.append(self.instructions_text)
        return build_style_profile(
            persona_id=os.environ.get("EXPERIMENT3_PERSONA_ID", "investor_operator"),
            display_name=persona_name,
            archetype=archetype,
            tone=tone,
            inspiration_note=inspiration,
            favorite_attack_angles=("unit economics", "contradictions", "legal risk"),
            support_other_investor_style="brief reinforcement",
            voice_id=self.voice_requested,
            extra_rules=tuple(extra_rules),
        )

    async def _emit_debug(self) -> None:
        debug_dict = {
            "experiment": "experiment_3",
            "state": self.state.value,
            "suppressed": self.state == VoiceState.SUPPRESSED,
            "speech_epoch": self.speech_epoch,
            "thread_brake": self.thread_brake,
            "voice_requested": self.voice_requested,
            "voice_resolved": self.voice_resolved,
            "scene_prompt": self.scene_prompt,
            "last_reason": self.last_reason,
            "active_response": self.active_speech_id is not None,
            "recent_turns": [
                {
                    "speaker": turn.speaker_label,
                    "text": turn.text,
                    "source": turn.source,
                }
                for turn in self.room_turns[-5:]
            ],
        }
        await self.send_event(
            make_event(
                "unmute.additional_outputs",
                args={"debug_dict": debug_dict},
            )
        )

    async def send_event(self, event: dict[str, Any]) -> None:
        try:
            await self.websocket.send_text(json.dumps(event))
        except RuntimeError:
            return
