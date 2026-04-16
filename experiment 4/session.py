from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import msgpack
import numpy as np
import sphn
import websockets

from audio_pipeline import StreamingChunker
from models import (
    DEFAULT_REASONING_EFFORT,
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_POLL_INTERVAL_MS,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VOICE,
    ENERGY_THRESHOLD,
    FRAME_SIZE,
    INTERRUPT_GATE_COOLDOWN_MS,
    INTERRUPT_GATE_MIN_PREFIX_WORDS,
    INTERRUPT_GATE_PREFIX_STEP_WORDS,
    INTERRUPT_GATE_THRESHOLD,
    INTERRUPT_GATE_WINDOW_TURNS,
    MIN_UNINTERRUPTIBLE_REPLY_MS,
    SAMPLE_RATE,
    SILENCE_FRAMES_TO_COMMIT,
    STT_FLUSH_TIMEOUT_S,
    STT_WS_URL,
    VoiceState,
    VoiceTurn,
    instructions_to_text,
    make_error,
    make_event,
    resolve_requested_voice,
)
from prompting import (
    DEFAULT_OUTPUT_CONSTRAINT,
    DIRECT_REPLY_OUTPUT_CONSTRAINT,
    InvestorPersona,
    build_generation_messages,
    build_style_profile,
    is_direct_address,
)


class STTProxy:
    def __init__(
        self,
        on_word: Callable[[str, float, str], Awaitable[None]],
        *,
        flush_timeout_s: float,
    ) -> None:
        self.websocket: websockets.ClientConnection | None = None
        self.reader_task: asyncio.Task[None] | None = None
        self.word_buffer: list[str] = []
        self.marker_futures: dict[int, asyncio.Future[str]] = {}
        self.on_word = on_word
        self.flush_timeout_s = flush_timeout_s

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
        sent = False
        try:
            await self.websocket.send(payload)
            sent = True
            return await asyncio.wait_for(future, timeout=self.flush_timeout_s)
        except asyncio.TimeoutError:
            self.marker_futures.pop(marker_id, None)
            if not future.done():
                future.cancel()
            return ""
        except Exception:
            self.marker_futures.pop(marker_id, None)
            if not future.done():
                future.cancel()
            raise
        finally:
            if self.marker_futures.get(marker_id) is future and (future.done() or not sent):
                self.marker_futures.pop(marker_id, None)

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
    cerebras_client: Any
    kokoro: Any
    interrupt_gate: Any | None = None
    default_voice: str = DEFAULT_VOICE
    model: str = DEFAULT_MODEL
    poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS


class RealtimeVoiceSession:
    HARD_STOP_CUES = (
        "shut up",
        "be quiet",
        "keep quiet",
        "stay low",
        "stop talking",
        "stop speaking",
        "that is enough",
        "that's enough",
        "that's it",
        "enough",
        "quiet",
        "stop",
    )
    WAKE_CUES = (
        "come back",
        "answer",
        "help",
        "respond",
        "talk",
        "speak",
    )
    SOFT_YIELD_CUES = (
        "let me finish",
        "let me answer",
        "let me speak",
        "let me talk",
        "hear me out",
        "hold on",
        "hang on",
        "wait",
        "one second",
        "give me a second",
        "i'm talking",
        "i am talking",
    )
    SOFT_YIELD_LINES = (
        "Okay, go on.",
        "Fine, continue.",
        "Alright, finish it.",
    )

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
        self.active_speech_id: str | None = None
        self.active_speech_started_at: float | None = None
        self.last_reason: str | None = None
        self.last_investor_line: str | None = None

        self.session_id: str | None = None
        self.participant_id: str | None = None

        self.chat_history: list[dict[str, str]] = []
        self.room_turns: list[VoiceTurn] = []
        self.pending_model_check = False
        self.latest_transcript_chunk: str | None = None
        self.last_gate_probability: float | None = None
        self.last_gate_window_text: str | None = None
        self.last_gate_source: str | None = None
        self.semantic_cooldown_until: float = 0.0
        self.next_partial_gate_word_threshold = INTERRUPT_GATE_MIN_PREFIX_WORDS
        self.room_speech_epoch = 0
        self.last_semantic_trigger_room_epoch = -1

        self.opus_reader = sphn.OpusStreamReader(SAMPLE_RATE)
        self.input_remainder = np.array([], dtype=np.float32)
        self.speech_active = False
        self.silence_frames = 0
        self.marker_counter = 0
        self.frames_since_flush = 0
        self.partial_text = ""
        self.room_started_during_ai_speech = False
        self.room_control_intent: str | None = None
        self.pending_soft_yield_text: str | None = None
        self.last_room_control_intent: str | None = None

        self.response_task: asyncio.Task[None] | None = None
        self.poll_task: asyncio.Task[None] | None = None
        self.generation_id = 0
        self.flush_lock = asyncio.Lock()

        self.stt = STTProxy(self._on_word, flush_timeout_s=STT_FLUSH_TIMEOUT_S)

    async def start(self) -> None:
        await self.stt.connect()
        self.poll_task = asyncio.create_task(self._poll_loop())

    async def close(self) -> None:
        if self.poll_task is not None:
            self.poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.poll_task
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
            self.last_reason = "session.start"
            await self._emit_debug()
            return
        if event_type == "session.stop":
            await self._cancel_response("session.stop")
            return
        if event_type == "voice.suppress":
            await self._apply_suppress(str(payload.get("reason") or "voice.suppress"))
            return
        if event_type == "voice.wake":
            await self._apply_wake(str(payload.get("reason") or "voice.wake"))
            return
        if event_type == "voice.cancel_active_speech":
            await self._cancel_response(str(payload.get("reason") or "voice.cancel_active_speech"))
            return
        if event_type == "scene.update":
            self.scene_prompt = str(payload.get("scenePrompt") or payload.get("scene_prompt") or "")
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
            await self._register_turn(turn)
            if turn.role != "ai":
                await self._maybe_trigger_generation_from_candidate(
                    turn.text,
                    source="context_push",
                    provisional=turn.provisional,
                )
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
        self.persona = self._build_persona()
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
        self.frames_since_flush += 1
        await self.stt.send_pcm(frame)

        if energy >= ENERGY_THRESHOLD:
            if not self.speech_active:
                self.speech_active = True
                self.silence_frames = 0
                self.room_speech_epoch += 1
                self.next_partial_gate_word_threshold = INTERRUPT_GATE_MIN_PREFIX_WORDS
                self.room_started_during_ai_speech = (
                    self.response_task is not None and not self.response_task.done()
                ) or self.state == VoiceState.SPEAKING
                self.room_control_intent = None
                self.pending_soft_yield_text = None
                if self.response_task is not None and not self.response_task.done():
                    if self._can_interrupt_active_reply():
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
                await self._flush_transcript_and_maybe_respond()

    async def _on_word(self, delta: str, start_time: float, partial_text: str) -> None:
        self.partial_text = partial_text
        await self._maybe_handle_room_control(partial_text)
        await self._maybe_trigger_partial_generation(partial_text)
        await self.send_event(
            make_event(
                "conversation.item.input_audio_transcription.delta",
                delta=delta,
                start_time=start_time,
            )
        )

    async def _poll_loop(self) -> None:
        interval = max(50, int(self.resources.poll_interval_ms)) / 1000.0
        try:
            while True:
                await asyncio.sleep(interval)
                await self._flush_transcript_and_maybe_respond()
        except asyncio.CancelledError:
            raise

    async def _flush_transcript_and_maybe_respond(self) -> None:
        async with self.flush_lock:
            transcript = ""
            if self.frames_since_flush > 0:
                self.marker_counter += 1
                transcript = await self.stt.flush(self.marker_counter)
                self.frames_since_flush = 0

            if transcript:
                room_control_intent = self.room_control_intent or self._classify_room_control_intent(
                    transcript
                )
                self.last_room_control_intent = room_control_intent
                allow_model_check = True
                if room_control_intent == "hard_stop":
                    self.pending_model_check = False
                    self.pending_soft_yield_text = None
                    if self.state != VoiceState.SUPPRESSED:
                        await self._apply_suppress("stop_command")
                    allow_model_check = False
                elif room_control_intent == "wake":
                    if self.state == VoiceState.SUPPRESSED:
                        await self._apply_wake("wake_command")
                elif room_control_intent == "soft_yield":
                    self.pending_model_check = False
                    allow_model_check = False

                turn = VoiceTurn(
                    id=uuid.uuid4().hex,
                    speaker_label="Room",
                    text=transcript,
                    source="speaker_context",
                    provisional=False,
                    timestamp=time.time(),
                )
                await self._register_turn(turn, allow_model_check=allow_model_check)
                if allow_model_check:
                    triggered = await self._maybe_trigger_generation_from_candidate(
                        transcript,
                        source="committed",
                        provisional=False,
                    )
                    if not triggered and self.resources.interrupt_gate is None:
                        self.pending_model_check = True

                if room_control_intent == "soft_yield" and self.pending_soft_yield_text:
                    scripted_line = self.pending_soft_yield_text
                    self.pending_soft_yield_text = None
                    await self._start_scripted_response("soft_yield", scripted_line)
            elif self.room_control_intent == "soft_yield" and self.pending_soft_yield_text:
                self.last_room_control_intent = self.room_control_intent
                scripted_line = self.pending_soft_yield_text
                self.pending_soft_yield_text = None
                self.pending_model_check = False
                await self._start_scripted_response("soft_yield", scripted_line)

            if not self.speech_active:
                self.room_control_intent = None
                self.room_started_during_ai_speech = False

            if (
                self.pending_model_check
                and self.state != VoiceState.SUPPRESSED
                and (self.response_task is None or self.response_task.done())
            ):
                await self._start_generation("poll")

    async def _register_turn(self, turn: VoiceTurn, *, allow_model_check: bool = True) -> None:
        self.room_turns.append(turn)
        self.room_turns = self.room_turns[-24:]
        self.latest_transcript_chunk = turn.text

        if turn.role != "ai":
            self.chat_history.append({"role": "user", "content": turn.text})
            self.chat_history = self.chat_history[-24:]

        await self._emit_debug()

    def _semantic_cooldown_active(self) -> bool:
        return time.monotonic() < self.semantic_cooldown_until

    def _count_words(self, text: str) -> int:
        return len([word for word in text.strip().split() if word])

    def _build_gate_window_text(self, candidate_text: str) -> str:
        candidate = candidate_text.strip()
        turns = [turn.text.strip() for turn in self.room_turns if turn.role != "ai" and turn.text.strip()]
        context = turns[-max(0, INTERRUPT_GATE_WINDOW_TURNS - 1) :]
        if not context or context[-1] != candidate:
            context.append(candidate)
        return " ".join(part for part in context if part)

    def _build_generation_window(
        self,
        candidate_text: str,
        *,
        provisional: bool,
    ) -> list[dict[str, str]]:
        window = [
            {
                "speaker": turn.speaker_label,
                "text": turn.text,
            }
            for turn in self.room_turns
        ]
        if not window or window[-1]["text"] != candidate_text:
            window.append(
                {
                    "speaker": "Room",
                    "text": candidate_text,
                    "source": "fast_lane" if provisional else "speaker_context",
                }
            )
        return window

    async def _maybe_trigger_partial_generation(self, partial_text: str) -> None:
        candidate = partial_text.strip()
        if not candidate:
            return
        if self.state == VoiceState.SUPPRESSED:
            return
        word_count = self._count_words(candidate)
        if word_count < INTERRUPT_GATE_MIN_PREFIX_WORDS:
            return
        if word_count < self.next_partial_gate_word_threshold:
            return
        self.next_partial_gate_word_threshold = word_count + INTERRUPT_GATE_PREFIX_STEP_WORDS
        await self._maybe_trigger_generation_from_candidate(
            candidate,
            source="partial_prefix",
            provisional=True,
        )

    async def _maybe_trigger_generation_from_candidate(
        self,
        candidate_text: str,
        *,
        source: str,
        provisional: bool,
    ) -> bool:
        candidate = candidate_text.strip()
        if not candidate:
            return False
        if self.state == VoiceState.SUPPRESSED:
            return False
        if self.response_task is not None and not self.response_task.done():
            return False
        if self.room_control_intent in {"hard_stop", "soft_yield"}:
            return False

        generation_window = self._build_generation_window(
            candidate,
            provisional=provisional,
        )
        direct_address = is_direct_address(candidate, self.persona)
        if direct_address:
            await self._start_generation(
                f"direct_address:{source}",
                latest_text_override=candidate,
                transcript_window_override=generation_window,
            )
            self.last_gate_source = f"direct_address:{source}"
            self.last_gate_window_text = candidate
            self.last_gate_probability = 1.0
            return True

        if self.resources.interrupt_gate is None:
            return False
        if self._semantic_cooldown_active():
            return False
        if self.last_semantic_trigger_room_epoch == self.room_speech_epoch:
            return False

        gate_window_text = self._build_gate_window_text(candidate)
        probability = await asyncio.to_thread(self.resources.interrupt_gate.score, gate_window_text)
        self.last_gate_probability = probability
        self.last_gate_window_text = gate_window_text
        self.last_gate_source = source
        if probability < INTERRUPT_GATE_THRESHOLD:
            return False

        self.semantic_cooldown_until = (
            time.monotonic() + (INTERRUPT_GATE_COOLDOWN_MS / 1000.0)
        )
        self.last_semantic_trigger_room_epoch = self.room_speech_epoch
        await self._start_generation(
            f"interrupt_gate:{source}",
            latest_text_override=candidate,
            transcript_window_override=generation_window,
        )
        return True

    async def _start_generation(
        self,
        reason: str,
        *,
        latest_text_override: str | None = None,
        transcript_window_override: list[dict[str, str]] | None = None,
    ) -> None:
        if self.state == VoiceState.SUPPRESSED:
            return
        if self.response_task is not None and not self.response_task.done():
            return

        self.generation_id += 1
        generation_id = self.generation_id
        self.pending_model_check = False
        self.last_reason = reason
        self.response_task = asyncio.create_task(
            self._generate_and_stream_response(
                generation_id,
                reason,
                latest_text_override=latest_text_override,
                transcript_window_override=transcript_window_override,
            )
        )
        await self._emit_debug()

    async def _generate_and_stream_response(
        self,
        generation_id: int,
        reason: str,
        *,
        latest_text_override: str | None = None,
        transcript_window_override: list[dict[str, str]] | None = None,
    ) -> None:
        response = {
            "object": "realtime.response",
            "status": "in_progress",
            "voice": self.voice_requested,
            "poll_interval_ms": self.resources.poll_interval_ms,
            "chat_history": self.chat_history,
        }
        await self.send_event(make_event("response.created", response=response))

        chunker = StreamingChunker()
        opus_writer = sphn.OpusStreamWriter(SAMPLE_RATE)
        raw_parts: list[str] = []
        spoken_parts: list[str] = []
        decided_silent = False
        started_speaking = False

        try:
            if self.resources.cerebras_client is None:
                raise RuntimeError("Cerebras client is not configured. Set CEREBRAS_API_KEY.")

            messages = build_generation_messages(
                self.persona,
                scene_prompt=self.scene_prompt,
                transcript_window=transcript_window_override or self.room_turns,
                latest_transcript=latest_text_override or self.latest_transcript_chunk,
                last_investor_line=self.last_investor_line,
                output_constraint=(
                    DEFAULT_OUTPUT_CONSTRAINT if reason == "poll" else DIRECT_REPLY_OUTPUT_CONSTRAINT
                ),
                allow_silence=(reason == "poll"),
            )
            stream = await self.resources.cerebras_client.chat.completions.create(
                model=self.resources.model,
                messages=messages,
                stream=True,
                temperature=0.2,
                max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
                reasoning_effort=DEFAULT_REASONING_EFFORT,
            )

            async for chunk in stream:
                if generation_id != self.generation_id:
                    return

                delta = str(chunk.choices[0].delta.content or "")
                if not delta:
                    continue

                raw_parts.append(delta)
                raw_text = "".join(raw_parts)
                stripped = raw_text.lstrip()
                if not stripped:
                    continue

                if not started_speaking:
                    if stripped == ".":
                        decided_silent = True
                        continue

                    started_speaking = True
                    self.state = VoiceState.SPEAKING
                    self.speech_epoch += 1
                    self.active_speech_id = uuid.uuid4().hex
                    self.active_speech_started_at = time.monotonic()
                    await self._emit_debug()

                    for speakable_chunk in chunker.add(raw_text):
                        spoken_parts.append(speakable_chunk)
                        await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)
                    continue

                for speakable_chunk in chunker.add(delta):
                    spoken_parts.append(speakable_chunk)
                    await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)

            if started_speaking:
                for speakable_chunk in chunker.flush():
                    spoken_parts.append(speakable_chunk)
                    await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)

            assistant_text = " ".join(part.strip() for part in spoken_parts if part.strip()).strip()
            if generation_id == self.generation_id and assistant_text:
                self.last_investor_line = assistant_text
                self.chat_history.append({"role": "assistant", "content": assistant_text})
                self.chat_history = self.chat_history[-24:]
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
                self.room_turns = self.room_turns[-24:]
                await self.send_event(make_event("response.text.done", text=assistant_text))
            elif decided_silent and generation_id == self.generation_id:
                self.last_reason = f"{reason}:."
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.send_event(make_error(f"generation failed: {exc}"))
        finally:
            if generation_id == self.generation_id:
                self.active_speech_id = None
                self.active_speech_started_at = None
                if self.state != VoiceState.SUPPRESSED:
                    self.state = VoiceState.LISTENING
                self.response_task = None
                await self.send_event(make_event("response.audio.done"))
                await self._emit_debug()

    async def _start_scripted_response(self, reason: str, text: str) -> None:
        clean = text.strip()
        if not clean or self.state == VoiceState.SUPPRESSED:
            return
        if self.response_task is not None and not self.response_task.done():
            return
        if self.speech_active:
            self.pending_soft_yield_text = clean
            return

        self.generation_id += 1
        generation_id = self.generation_id
        self.pending_model_check = False
        self.last_reason = reason
        self.response_task = asyncio.create_task(
            self._stream_scripted_response(generation_id, reason, clean)
        )
        await self._emit_debug()

    async def _stream_scripted_response(
        self,
        generation_id: int,
        reason: str,
        text: str,
    ) -> None:
        response = {
            "object": "realtime.response",
            "status": "in_progress",
            "voice": self.voice_requested,
            "poll_interval_ms": self.resources.poll_interval_ms,
            "chat_history": self.chat_history,
            "scripted": True,
            "reason": reason,
        }
        await self.send_event(make_event("response.created", response=response))

        chunker = StreamingChunker()
        opus_writer = sphn.OpusStreamWriter(SAMPLE_RATE)
        spoken_parts: list[str] = []

        try:
            self.state = VoiceState.SPEAKING
            self.speech_epoch += 1
            self.active_speech_id = uuid.uuid4().hex
            self.active_speech_started_at = time.monotonic()
            await self._emit_debug()

            for speakable_chunk in chunker.add(text):
                spoken_parts.append(speakable_chunk)
                await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)
            for speakable_chunk in chunker.flush():
                spoken_parts.append(speakable_chunk)
                await self._send_tts_chunk(generation_id, speakable_chunk, opus_writer)

            assistant_text = " ".join(part.strip() for part in spoken_parts if part.strip()).strip()
            if generation_id == self.generation_id and assistant_text:
                self.last_investor_line = assistant_text
                self.chat_history.append({"role": "assistant", "content": assistant_text})
                self.chat_history = self.chat_history[-24:]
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
                self.room_turns = self.room_turns[-24:]
                await self.send_event(make_event("response.text.done", text=assistant_text))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.send_event(make_error(f"scripted response failed: {exc}"))
        finally:
            if generation_id == self.generation_id:
                self.active_speech_id = None
                self.active_speech_started_at = None
                if self.state != VoiceState.SUPPRESSED:
                    self.state = VoiceState.LISTENING
                self.response_task = None
                await self.send_event(make_event("response.audio.done"))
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
        self.last_reason = reason
        previous_task = self.response_task
        self.response_task = None
        self.active_speech_id = None
        self.active_speech_started_at = None

        if previous_task is not None and not previous_task.done():
            self.state = VoiceState.CANCELING
            previous_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await previous_task

        if self.state != VoiceState.SUPPRESSED:
            self.state = VoiceState.LISTENING
        await self._emit_debug()

    async def _apply_suppress(self, reason: str) -> None:
        await self._cancel_response(reason)
        self.state = VoiceState.SUPPRESSED
        self.last_reason = reason
        await self._emit_debug()

    async def _apply_wake(self, reason: str) -> None:
        self.state = VoiceState.LISTENING
        self.last_reason = reason
        await self._emit_debug()

    def _normalize_room_text(self, text: str | None) -> str:
        lowered = (text or "").strip().lower()
        normalized = re.sub(r"[^a-z0-9']+", " ", lowered)
        return " ".join(normalized.split())

    def _contains_any_cue(self, text: str, cues: tuple[str, ...]) -> bool:
        return any(
            text == cue
            or text.startswith(f"{cue} ")
            or text.endswith(f" {cue}")
            or f" {cue} " in text
            for cue in cues
        )

    def _classify_room_control_intent(self, text: str | None) -> str | None:
        normalized = self._normalize_room_text(text)
        if not normalized:
            return None

        if self._contains_any_cue(normalized, self.HARD_STOP_CUES):
            return "hard_stop"

        if self.state == VoiceState.SUPPRESSED:
            mentions_investor = any(
                cue in normalized
                for cue in (self.persona.display_name.lower(), "investor", "judge")
            )
            if mentions_investor and self._contains_any_cue(normalized, self.WAKE_CUES):
                return "wake"
            if normalized in self.WAKE_CUES:
                return "wake"

        if self.room_started_during_ai_speech:
            mentions_investor = any(
                cue in normalized
                for cue in (self.persona.display_name.lower(), "investor", "judge")
            )
            if self._contains_any_cue(normalized, self.SOFT_YIELD_CUES):
                return "soft_yield"
            if mentions_investor and any(
                cue in normalized
                for cue in ("listen", "let me", "hold on", "hang on", "wait")
            ):
                return "soft_yield"

        return None

    def _choose_soft_yield_text(self) -> str:
        return random.choice(self.SOFT_YIELD_LINES)

    async def _maybe_handle_room_control(self, partial_text: str) -> None:
        if not partial_text:
            return
        if self.room_control_intent is not None:
            return

        intent = self._classify_room_control_intent(partial_text)
        if intent is None:
            return

        self.room_control_intent = intent
        self.last_room_control_intent = intent

        if intent == "hard_stop":
            self.pending_soft_yield_text = None
            self.pending_model_check = False
            if self.state != VoiceState.SUPPRESSED:
                await self._apply_suppress("stop_command")
            return

        if intent == "wake":
            if self.state == VoiceState.SUPPRESSED:
                await self._apply_wake("wake_command")
            return

        if intent == "soft_yield":
            self.pending_soft_yield_text = self._choose_soft_yield_text()
            self.pending_model_check = False
            if self.response_task is not None and not self.response_task.done():
                await self._cancel_response("soft_yield")

    def _build_persona(self) -> InvestorPersona:
        persona_name = os.environ.get("EXPERIMENT4_PERSONA_NAME", "Judge 2")
        archetype = os.environ.get(
            "EXPERIMENT4_PERSONA_ARCHETYPE",
            "calm, highly strategic investor judge",
        )
        tone = os.environ.get(
            "EXPERIMENT4_PERSONA_TONE",
            "measured, surgical, quietly intimidating",
        )
        extra_rules = []
        if self.instructions_text:
            extra_rules.append(self.instructions_text)
        return build_style_profile(
            persona_id=os.environ.get("EXPERIMENT4_PERSONA_ID", "judge_2"),
            display_name=persona_name,
            archetype=archetype,
            tone=tone,
            extra_rules=tuple(extra_rules),
        )

    def _can_interrupt_active_reply(self) -> bool:
        if self.active_speech_started_at is None:
            return True
        elapsed_ms = (time.monotonic() - self.active_speech_started_at) * 1000.0
        return elapsed_ms >= MIN_UNINTERRUPTIBLE_REPLY_MS

    async def _emit_debug(self) -> None:
        debug_dict = {
            "experiment": "experiment_4",
            "state": self.state.value,
            "suppressed": self.state == VoiceState.SUPPRESSED,
            "speech_epoch": self.speech_epoch,
            "voice_requested": self.voice_requested,
            "voice_resolved": self.voice_resolved,
            "scene_prompt": self.scene_prompt,
            "last_reason": self.last_reason,
            "active_response": self.response_task is not None and not self.response_task.done(),
            "active_speech_id": self.active_speech_id,
            "active_speech_started_at": self.active_speech_started_at,
            "min_uninterruptible_reply_ms": MIN_UNINTERRUPTIBLE_REPLY_MS,
            "poll_interval_ms": self.resources.poll_interval_ms,
            "latest_transcript_chunk": self.latest_transcript_chunk,
            "last_investor_line": self.last_investor_line,
            "interrupt_gate_enabled": self.resources.interrupt_gate is not None,
            "interrupt_gate_threshold": INTERRUPT_GATE_THRESHOLD,
            "interrupt_gate_cooldown_ms": INTERRUPT_GATE_COOLDOWN_MS,
            "interrupt_gate_min_prefix_words": INTERRUPT_GATE_MIN_PREFIX_WORDS,
            "interrupt_gate_prefix_step_words": INTERRUPT_GATE_PREFIX_STEP_WORDS,
            "interrupt_gate_window_turns": INTERRUPT_GATE_WINDOW_TURNS,
            "semantic_cooldown_active": self._semantic_cooldown_active(),
            "semantic_cooldown_until": self.semantic_cooldown_until,
            "last_gate_probability": self.last_gate_probability,
            "last_gate_source": self.last_gate_source,
            "last_gate_window_text": self.last_gate_window_text,
            "last_room_control_intent": self.last_room_control_intent,
            "pending_soft_yield_text": self.pending_soft_yield_text,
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
