from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any

import httpx
import msgpack
import numpy as np
import sphn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.websockets import WebSocketState
from kokoro_onnx import Kokoro
from openai import AsyncOpenAI
from pydantic import BaseModel

SAMPLE_RATE = 24000
FRAME_SIZE = 1920
ENERGY_THRESHOLD = float(os.environ.get("EXPERIMENT2_ENERGY_THRESHOLD", "0.003"))
SILENCE_FRAMES_TO_COMMIT = int(
    os.environ.get("EXPERIMENT2_SILENCE_FRAMES_TO_COMMIT", "6")
)
DEFAULT_MODEL = os.environ.get(
    "EXPERIMENT2_LLM_MODEL", "gpt-oss-120b"
)
DEFAULT_VOICE = os.environ.get("EXPERIMENT2_DEFAULT_VOICE", "af_sarah")
STT_WS_URL = os.environ.get(
    "EXPERIMENT2_STT_WS_URL", "ws://127.0.0.1:8090/api/asr-streaming"
)
STT_HTTP_URL = os.environ.get(
    "EXPERIMENT2_STT_HTTP_URL", "http://127.0.0.1:8090/api/build_info"
)
LLM_BASE_URL = os.environ.get(
    "EXPERIMENT2_LLM_BASE_URL", "https://api.cerebras.ai/v1"
).rstrip("/")
LLM_MODELS_URL = f"{LLM_BASE_URL}/models"
LLM_API_KEY = os.environ.get("EXPERIMENT2_LLM_API_KEY") or os.environ.get(
    "CEREBRAS_API_KEY"
)
DEFAULT_SYSTEM_PROMPT = (
    "You are a sharp investor in a live pitch battle. Keep responses short, spoken, "
    "and high-energy. Prefer punchy clauses over long paragraphs."
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("experiment2.browser_backend")

VOICE_PRESETS = [
    {"name": "Sarah", "path_on_server": "af_sarah"},
    {"name": "Heart", "path_on_server": "af_heart"},
    {"name": "Puck", "path_on_server": "am_puck"},
    {"name": "Emma", "path_on_server": "bf_emma"},
]

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def random_id(prefix: str) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return prefix + "_" + "".join(random.choices(alphabet, k=21))


def make_event(event_type: str, **payload: Any) -> dict[str, Any]:
    return {"type": event_type, "event_id": random_id("event"), **payload}


def resolve_kokoro_paths() -> tuple[Path, Path]:
    base = Path(os.path.expanduser("~/.cache/kokoro-onnx"))
    model = Path(os.path.expanduser(os.environ.get("KOKORO_MODEL_PATH", str(base / "kokoro-v1.0.onnx"))))
    voices = Path(os.path.expanduser(os.environ.get("KOKORO_VOICES_PATH", str(base / "voices-v1.0.bin"))))
    return model, voices


def load_kokoro() -> Kokoro:
    model, voices = resolve_kokoro_paths()
    if not model.exists():
        raise FileNotFoundError(f"Kokoro model not found: {model}")
    if not voices.exists():
        raise FileNotFoundError(f"Kokoro voices not found: {voices}")
    return Kokoro(str(model), str(voices))


KOKORO = load_kokoro()
LLM_CLIENT = AsyncOpenAI(api_key=LLM_API_KEY or "EMPTY", base_url=LLM_BASE_URL)


def extract_stream_text(chunk: Any) -> str:
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    return str(getattr(delta, "content", "") or "")


def instructions_to_text(instructions: Any) -> str:
    if not instructions:
        return DEFAULT_SYSTEM_PROMPT
    if isinstance(instructions, dict):
        kind = instructions.get("type")
        if kind == "constant":
            text = str(instructions.get("text", "")).strip()
            return text or DEFAULT_SYSTEM_PROMPT
        if kind == "smalltalk":
            return DEFAULT_SYSTEM_PROMPT
        if kind == "guess_animal":
            return (
                "You are playing a fast spoken guessing game about animals. "
                "Keep clues short and playful."
            )
        if kind == "quiz_show":
            return (
                "You are a sarcastic spoken quiz-show host. Keep responses short, "
                "energetic, and easy to say aloud."
            )
    if isinstance(instructions, str):
        return instructions.strip() or DEFAULT_SYSTEM_PROMPT
    return DEFAULT_SYSTEM_PROMPT


class HealthStatus(BaseModel):
    tts_up: bool
    stt_up: bool
    llm_up: bool
    voice_cloning_up: bool = False

    @property
    def ok(self) -> bool:
        return self.tts_up and self.stt_up and self.llm_up

    def to_dict(self) -> dict[str, Any]:
        return {
            "tts_up": self.tts_up,
            "stt_up": self.stt_up,
            "llm_up": self.llm_up,
            "voice_cloning_up": self.voice_cloning_up,
            "ok": self.ok,
        }


class StreamingChunker:
    def __init__(self, soft_limit: int = 80, hard_limit: int = 140) -> None:
        self.soft_limit = soft_limit
        self.hard_limit = hard_limit
        self.buffer = ""

    def add(self, token_text: str) -> list[str]:
        self.buffer += token_text
        chunks: list[str] = []
        while True:
            chunk = self._pop_next_chunk(force=False)
            if chunk is None:
                break
            chunks.append(chunk)
        return chunks

    def flush(self) -> list[str]:
        chunks: list[str] = []
        while True:
            chunk = self._pop_next_chunk(force=True)
            if chunk is None:
                break
            chunks.append(chunk)
        return chunks

    def _pop_next_chunk(self, force: bool) -> str | None:
        text = self.buffer
        if not text.strip():
            self.buffer = ""
            return None

        strong_matches = list(re.finditer(r"[.!?](?=(?:['\")\]]|\s|$))", text))
        if strong_matches:
            return self._take(strong_matches[0].end())

        if len(text) >= self.soft_limit:
            for needle in [",", ";", ":"]:
                idx = text.rfind(needle)
                if idx >= self.soft_limit // 2:
                    return self._take(idx + 1)

        if len(text) >= self.hard_limit:
            idx = text.rfind(" ")
            if idx > 0:
                return self._take(idx + 1)

        if force:
            return self._take(len(text))
        return None

    def _take(self, cut: int) -> str:
        chunk = self.buffer[:cut].strip()
        self.buffer = self.buffer[cut:].lstrip()
        return chunk


class VoiceCatalogEntry(BaseModel):
    name: str | None
    comment: str
    good: bool
    instructions: dict[str, Any] | None
    source: dict[str, Any]


def build_voice_catalog() -> list[dict[str, Any]]:
    voices = []
    for voice in VOICE_PRESETS:
        voices.append(
            VoiceCatalogEntry(
                name=voice["name"],
                comment="Kokoro voice",
                good=True,
                instructions={"type": "smalltalk", "language": "en"},
                source={
                    "source_type": "file",
                    "path_on_server": voice["path_on_server"],
                    "description": "Local Kokoro voice",
                },
            ).model_dump()
        )
    return voices


class STTProxy:
    def __init__(self) -> None:
        self.websocket: websockets.ClientConnection | None = None
        self.reader_task: asyncio.Task[None] | None = None
        self.word_buffer: list[str] = []
        self.marker_futures: dict[int, asyncio.Future[str]] = {}
        self.message_callback: Any = None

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
            with contextlib.suppress(asyncio.CancelledError):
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
                    if self.message_callback is not None:
                        await self.message_callback(
                            make_event(
                                "conversation.item.input_audio_transcription.delta",
                                delta=text,
                                start_time=float(data.get("start_time", 0.0)),
                            )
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


class BrowserVoiceSession:
    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.session_id = random_id("session")
        self.voice = DEFAULT_VOICE
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.allow_recording = False
        self.chat_history: list[dict[str, str]] = []
        self.opus_reader = sphn.OpusStreamReader(SAMPLE_RATE)
        self.input_remainder = np.array([], dtype=np.float32)
        self.speech_active = False
        self.silence_frames = 0
        self.marker_counter = 0
        self.response_task: asyncio.Task[None] | None = None
        self.stt = STTProxy()
        self.stt.message_callback = self.send_event
        self.audio_frames_seen = 0
        self.audio_messages_seen = 0

    async def start(self) -> None:
        logger.info("[%s] session start", self.session_id)
        await self.stt.connect()

    async def close(self) -> None:
        logger.info("[%s] session close", self.session_id)
        if self.response_task is not None:
            self.response_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.response_task
        await self.stt.close()

    async def handle_client_event(self, raw_text: str) -> None:
        data = json.loads(raw_text)
        msg_type = data.get("type")
        if msg_type == "session.update":
            session = data.get("session", {})
            self.voice = str(session.get("voice") or DEFAULT_VOICE)
            self.allow_recording = bool(session.get("allow_recording", False))
            self.system_prompt = instructions_to_text(session.get("instructions"))
            logger.info(
                "[%s] session.update voice=%s allow_recording=%s",
                self.session_id,
                self.voice,
                self.allow_recording,
            )
            await self.send_event(
                make_event(
                    "session.updated",
                    session={
                        "instructions": session.get("instructions"),
                        "voice": self.voice,
                        "allow_recording": self.allow_recording,
                    },
                )
            )
        elif msg_type == "input_audio_buffer.append":
            await self.handle_input_audio(data.get("audio", ""))

    async def handle_input_audio(self, audio_b64: str) -> None:
        if not audio_b64:
            return

        self.audio_messages_seen += 1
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

    async def _process_frame(self, frame: np.ndarray) -> None:
        self.audio_frames_seen += 1
        energy = float(np.mean(np.abs(frame))) if frame.size else 0.0
        if self.audio_frames_seen <= 5 or self.audio_frames_seen % 25 == 0:
            logger.info(
                "[%s] audio frame=%d energy=%.5f speech_active=%s",
                self.session_id,
                self.audio_frames_seen,
                energy,
                self.speech_active,
            )
        if energy >= ENERGY_THRESHOLD:
            if not self.speech_active:
                self.speech_active = True
                self.silence_frames = 0
                if self.response_task is not None and not self.response_task.done():
                    self.response_task.cancel()
                    logger.info("[%s] interrupting active response due to new speech", self.session_id)
                    await self.send_event(make_event("unmute.interrupted_by_vad"))
                logger.info("[%s] speech started", self.session_id)
                await self.send_event(make_event("input_audio_buffer.speech_started"))
            else:
                self.silence_frames = 0
        elif self.speech_active:
            self.silence_frames += 1
            if self.silence_frames >= SILENCE_FRAMES_TO_COMMIT:
                self.speech_active = False
                self.silence_frames = 0
                logger.info("[%s] speech stopped, flushing transcript", self.session_id)
                await self.send_event(make_event("input_audio_buffer.speech_stopped"))
                self.marker_counter += 1
                transcript = await self.stt.flush(self.marker_counter)
                if transcript:
                    logger.info("[%s] transcript committed: %r", self.session_id, transcript)
                    self.chat_history.append({"role": "user", "content": transcript})
                    self.response_task = asyncio.create_task(
                        self.generate_and_stream_response()
                    )
                else:
                    logger.info("[%s] transcript flush produced empty text", self.session_id)

        await self.stt.send_pcm(frame)

    async def generate_and_stream_response(self) -> None:
        logger.info("[%s] generating response with %d chat messages", self.session_id, len(self.chat_history))
        response = {
            "object": "realtime.response",
            "status": "in_progress",
            "voice": self.voice,
            "chat_history": self.chat_history,
        }
        await self.send_event(make_event("response.created", response=response))

        try:
            messages = [
                {"role": "system", "content": self.system_prompt},
                *self.chat_history,
            ]
            stream = await LLM_CLIENT.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=messages,
                stream=True,
            )
            chunker = StreamingChunker()
            opus_writer = sphn.OpusStreamWriter(SAMPLE_RATE)
            assistant_parts: list[str] = []

            async with stream:
                async for chunk in stream:
                    token_text = extract_stream_text(chunk)
                    if not token_text:
                        continue
                    assistant_parts.append(token_text)
                    if len(assistant_parts) == 1:
                        logger.info(
                            "[%s] received first non-empty model token",
                            self.session_id,
                        )
                    for speakable_chunk in chunker.add(token_text):
                        await self._send_tts_chunk(speakable_chunk, opus_writer)

            for speakable_chunk in chunker.flush():
                await self._send_tts_chunk(speakable_chunk, opus_writer)

            assistant_text = "".join(assistant_parts).strip()
            if assistant_text:
                self.chat_history.append(
                    {"role": "assistant", "content": assistant_text}
                )
                logger.info("[%s] assistant text complete: %r", self.session_id, assistant_text)
                await self.send_event(
                    make_event("response.text.done", text=assistant_text)
                )
            await self.send_event(make_event("response.audio.done"))
        except asyncio.CancelledError:
            logger.info("[%s] response task cancelled", self.session_id)
            await self.send_event(make_event("response.audio.done"))
            raise

    async def _send_tts_chunk(
        self, text: str, opus_writer: sphn.OpusStreamWriter
    ) -> None:
        clean = text.strip()
        if not clean:
            return
        logger.info("[%s] tts chunk: %r", self.session_id, clean)
        await self.send_event(make_event("response.text.delta", delta=clean))
        samples, sample_rate = await asyncio.to_thread(
            self._synthesize, clean, self.voice
        )
        pcm = np.asarray(samples, dtype=np.float32)
        if sample_rate != SAMPLE_RATE:
            raise RuntimeError(
                f"Kokoro returned unexpected sample rate {sample_rate}, expected {SAMPLE_RATE}"
            )

        for start in range(0, len(pcm), FRAME_SIZE):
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

    def _synthesize(self, text: str, voice: str) -> tuple[Any, int]:
        try:
            return KOKORO.create(text, voice=voice, speed=1.0, lang="en-us")
        except TypeError:
            return KOKORO.create(text, voice, 1.0)

    async def send_event(self, event: dict[str, Any]) -> None:
        if (
            self.websocket.application_state == WebSocketState.DISCONNECTED
            or self.websocket.client_state == WebSocketState.DISCONNECTED
        ):
            return
        await self.websocket.send_text(json.dumps(event))


async def check_health() -> HealthStatus:
    model_path, voices_path = resolve_kokoro_paths()
    tts_up = model_path.exists() and voices_path.exists()
    async with httpx.AsyncClient(timeout=2.0) as client:
        try:
            stt_res = await client.get(STT_HTTP_URL)
            stt_up = stt_res.status_code == 200
        except Exception:
            stt_up = False
        try:
            headers = (
                {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}
            )
            llm_res = await client.get(LLM_MODELS_URL, headers=headers)
            llm_up = llm_res.status_code == 200
        except Exception:
            llm_up = False
    return HealthStatus(tts_up=tts_up, stt_up=stt_up, llm_up=llm_up)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Experiment 2 browser backend is running."}


@app.get("/v1/health")
async def v1_health() -> dict[str, Any]:
    return (await check_health()).to_dict()


@app.get("/v1/voices")
async def v1_voices() -> list[dict[str, Any]]:
    return build_voice_catalog()


@app.websocket("/v1/realtime")
async def realtime_route(websocket: WebSocket) -> None:
    await websocket.accept(subprotocol="realtime")
    session = BrowserVoiceSession(websocket)
    try:
        await session.start()
        while True:
            raw = await websocket.receive_text()
            await session.handle_client_event(raw)
    except WebSocketDisconnect:
        return
    finally:
        await session.close()
