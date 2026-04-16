from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
import wave
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import sphn
import websockets
from kokoro_onnx import Kokoro

SAMPLE_RATE = 24000
FRAME_SIZE = 1920
DEFAULT_INPUT_TEXT = "hello investor are you there"
DEFAULT_INPUT_VOICE = "af_sarah"
POST_UTTERANCE_SILENCE_FRAMES = 30
FRAME_SEND_INTERVAL_SEC = 0.02


@dataclass
class ProbeResult:
    base_url: str
    input_audio_source: str
    input_voice: str
    health_ok: bool
    voices_ok: bool
    websocket_ok: bool
    session_updated: bool
    transcript_received: bool
    response_created: bool
    response_text_received: bool
    response_audio_received: bool
    response_audio_done: bool
    voice_count: int
    selected_voice: str | None
    transcript: str
    first_response_text: str | None
    full_response_text: str
    first_error: str | None
    failure_stage: str | None
    audio_packets_received: int
    audio_samples_decoded: int
    audio_duration_sec: float
    audio_rms: float
    audio_peak: float
    audio_artifact_path: str | None
    timings_ms: dict[str, float | None]

    @property
    def passed(self) -> bool:
        return all(
            [
                self.health_ok,
                self.voices_ok,
                self.websocket_ok,
                self.session_updated,
                self.transcript_received,
                self.response_created,
                self.response_text_received,
                self.response_audio_received,
                self.response_audio_done,
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "input_audio_source": self.input_audio_source,
            "input_voice": self.input_voice,
            "passed": self.passed,
            "health_ok": self.health_ok,
            "voices_ok": self.voices_ok,
            "websocket_ok": self.websocket_ok,
            "session_updated": self.session_updated,
            "transcript_received": self.transcript_received,
            "response_created": self.response_created,
            "response_text_received": self.response_text_received,
            "response_audio_received": self.response_audio_received,
            "response_audio_done": self.response_audio_done,
            "voice_count": self.voice_count,
            "selected_voice": self.selected_voice,
            "transcript": self.transcript,
            "first_response_text": self.first_response_text,
            "full_response_text": self.full_response_text,
            "first_error": self.first_error,
            "failure_stage": self.failure_stage,
            "audio_packets_received": self.audio_packets_received,
            "audio_samples_decoded": self.audio_samples_decoded,
            "audio_duration_sec": self.audio_duration_sec,
            "audio_rms": self.audio_rms,
            "audio_peak": self.audio_peak,
            "audio_artifact_path": self.audio_artifact_path,
            "timings_ms": self.timings_ms,
        }


def resolve_ws_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    return f"{scheme}://{parsed.netloc}{path}/v1/realtime" if path else f"{scheme}://{parsed.netloc}/v1/realtime"


def load_kokoro() -> Kokoro:
    base = Path.home() / ".cache" / "kokoro-onnx"
    return Kokoro(str(base / "kokoro-v1.0.onnx"), str(base / "voices-v1.0.bin"))


def synthesize_input_audio(text: str, voice: str) -> np.ndarray:
    kokoro = load_kokoro()
    try:
        samples, sample_rate = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
    except TypeError:
        samples, sample_rate = kokoro.create(text, voice, 1.0)
    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(f"Unexpected Kokoro sample rate {sample_rate}")
    return np.asarray(samples, dtype=np.float32)


def slugify_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    safe_netloc = parsed.netloc.replace(":", "_")
    return safe_netloc or "server"


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def encode_audio_frames(audio: np.ndarray) -> list[str]:
    writer = sphn.OpusStreamWriter(SAMPLE_RATE)
    payloads: list[str] = []
    for start in range(0, len(audio), FRAME_SIZE):
        frame = audio[start : start + FRAME_SIZE]
        if len(frame) < FRAME_SIZE:
            frame = np.pad(frame, (0, FRAME_SIZE - len(frame)))
        opus = writer.append_pcm(frame)
        if opus:
            payloads.append(base64.b64encode(opus).decode("utf-8"))

    silence = np.zeros(FRAME_SIZE, dtype=np.float32)
    # Keep sending silence after the utterance so transcript-timeout based servers
    # still receive frames after the final STT delta and can close the turn.
    for _ in range(POST_UTTERANCE_SILENCE_FRAMES):
        opus = writer.append_pcm(silence)
        if opus:
            payloads.append(base64.b64encode(opus).decode("utf-8"))

    return payloads


async def fetch_health(base_url: str) -> tuple[bool, dict[str, Any] | None]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{base_url}/v1/health")
            response.raise_for_status()
            payload = response.json()
            return bool(payload.get("ok")), payload
    except Exception:
        return False, None


async def fetch_voices(base_url: str) -> tuple[bool, list[dict[str, Any]]]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{base_url}/v1/voices")
            response.raise_for_status()
            payload = response.json()
            ok = isinstance(payload, list) and len(payload) > 0
            return ok, payload if isinstance(payload, list) else []
    except Exception:
        return False, []


async def run_probe(
    base_url: str,
    input_text: str,
    input_voice: str,
    timeout_sec: float,
    artifact_dir: Path | None,
) -> ProbeResult:
    health_ok, _health_payload = await fetch_health(base_url)
    voices_ok, voices = await fetch_voices(base_url)

    selected_voice = None
    if voices:
        try:
            selected_voice = voices[0]["source"]["path_on_server"]
        except Exception:
            selected_voice = None

    if not selected_voice:
        selected_voice = "af_sarah"

    audio_payloads = encode_audio_frames(synthesize_input_audio(input_text, input_voice))

    websocket_ok = False
    session_updated = False
    transcript_received = False
    response_created = False
    response_text_received = False
    response_audio_received = False
    response_audio_done = False
    transcript_parts: list[str] = []
    response_text_parts: list[str] = []
    first_response_text: str | None = None
    first_error: str | None = None
    user_turn_started = False
    audio_reader: sphn.OpusStreamReader | None = None
    decoded_audio_chunks: list[np.ndarray] = []
    audio_packets_received = 0

    t0 = time.perf_counter()
    timings: dict[str, float | None] = {
        "session_updated_ms": None,
        "speech_started_ms": None,
        "speech_stopped_ms": None,
        "first_transcript_ms": None,
        "response_created_ms": None,
        "first_response_text_ms": None,
        "first_response_audio_ms": None,
        "response_audio_done_ms": None,
    }

    try:
        async with websockets.connect(
            resolve_ws_url(base_url),
            subprotocols=["realtime"],
            open_timeout=5,
            close_timeout=2,
        ) as ws:
            websocket_ok = True

            await ws.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "instructions": {"type": "smalltalk", "language": "en"},
                            "voice": selected_voice,
                            "allow_recording": False,
                        },
                    }
                )
            )

            raw = await asyncio.wait_for(ws.recv(), timeout=5)
            data = json.loads(raw)
            if data.get("type") == "session.updated":
                session_updated = True
                timings["session_updated_ms"] = round(
                    (time.perf_counter() - t0) * 1000, 1
                )

            async def send_audio() -> None:
                for payload in audio_payloads:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": payload,
                            }
                        )
                    )
                    await asyncio.sleep(FRAME_SEND_INTERVAL_SEC)

            async def receive_messages() -> None:
                nonlocal first_error
                nonlocal first_response_text
                nonlocal response_audio_done
                nonlocal response_audio_received
                nonlocal response_created
                nonlocal response_text_received
                nonlocal transcript_received
                nonlocal user_turn_started
                nonlocal audio_reader
                nonlocal audio_packets_received
                nonlocal decoded_audio_chunks

                deadline = time.perf_counter() + timeout_sec
                while time.perf_counter() < deadline:
                    remaining = deadline - time.perf_counter()
                    raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, remaining))
                    data = json.loads(raw)
                    msg_type = data.get("type")
                    now_ms = round((time.perf_counter() - t0) * 1000, 1)

                    if msg_type == "error" and first_error is None:
                        first_error = json.dumps(data)
                    elif msg_type == "input_audio_buffer.speech_started":
                        user_turn_started = True
                        timings["speech_started_ms"] = (
                            timings["speech_started_ms"] or now_ms
                        )
                    elif msg_type == "input_audio_buffer.speech_stopped":
                        timings["speech_stopped_ms"] = (
                            timings["speech_stopped_ms"] or now_ms
                        )
                    elif msg_type == "conversation.item.input_audio_transcription.delta":
                        user_turn_started = True
                        transcript_received = True
                        transcript_parts.append(str(data.get("delta", "")))
                        timings["first_transcript_ms"] = (
                            timings["first_transcript_ms"] or now_ms
                        )
                    elif msg_type == "response.created":
                        if user_turn_started:
                            response_created = True
                            timings["response_created_ms"] = (
                                timings["response_created_ms"] or now_ms
                            )
                    elif msg_type == "response.text.delta":
                        if response_created:
                            response_text_received = True
                            if first_response_text is None:
                                first_response_text = str(data.get("delta", ""))
                            response_text_parts.append(str(data.get("delta", "")))
                            timings["first_response_text_ms"] = (
                                timings["first_response_text_ms"] or now_ms
                            )
                    elif msg_type == "response.audio.delta":
                        if response_created:
                            response_audio_received = True
                            if audio_reader is None:
                                audio_reader = sphn.OpusStreamReader(SAMPLE_RATE)
                            audio_packets_received += 1
                            opus_bytes = base64.b64decode(str(data.get("delta", "")))
                            decoded = audio_reader.append_bytes(opus_bytes)
                            if decoded.size:
                                decoded_audio_chunks.append(
                                    np.asarray(decoded, dtype=np.float32)
                                )
                            timings["first_response_audio_ms"] = (
                                timings["first_response_audio_ms"] or now_ms
                            )
                    elif msg_type == "response.audio.done":
                        if response_created:
                            response_audio_done = True
                            timings["response_audio_done_ms"] = now_ms
                            return

            sender = asyncio.create_task(send_audio())
            receiver = asyncio.create_task(receive_messages())
            try:
                await sender
                await receiver
            finally:
                for task in (sender, receiver):
                    if not task.done():
                        task.cancel()
                for task in (sender, receiver):
                    with suppress(asyncio.CancelledError):
                        await task
    except Exception as exc:
        if first_error is None:
            first_error = repr(exc)

    decoded_audio = (
        np.concatenate(decoded_audio_chunks, axis=0)
        if decoded_audio_chunks
        else np.array([], dtype=np.float32)
    )
    audio_duration_sec = (
        round(float(decoded_audio.shape[0]) / SAMPLE_RATE, 3)
        if decoded_audio.size
        else 0.0
    )
    audio_rms = (
        round(float(np.sqrt(np.mean(decoded_audio**2))), 6)
        if decoded_audio.size
        else 0.0
    )
    audio_peak = (
        round(float(np.max(np.abs(decoded_audio))), 6)
        if decoded_audio.size
        else 0.0
    )

    audio_artifact_path: str | None = None
    if artifact_dir is not None and decoded_audio.size:
        audio_path = artifact_dir / f"{slugify_base_url(base_url)}_response.wav"
        write_wav(audio_path, decoded_audio, SAMPLE_RATE)
        audio_artifact_path = str(audio_path)

    full_response_text = "".join(response_text_parts).strip()

    failure_stage: str | None = None
    if not health_ok:
        failure_stage = "health"
    elif not voices_ok:
        failure_stage = "voices"
    elif not websocket_ok or not session_updated:
        failure_stage = "websocket_setup"
    elif not transcript_received:
        failure_stage = "stt_or_turn_detection"
    elif not response_created:
        failure_stage = "response_not_started"
    elif not response_text_received and not response_audio_received:
        failure_stage = "llm_or_generation_stall"
    elif response_text_received and not response_audio_received:
        failure_stage = "tts_or_audio_delivery"
    elif response_audio_received and not response_audio_done:
        failure_stage = "audio_stream_incomplete"
    elif response_audio_received and decoded_audio.size == 0:
        failure_stage = "audio_decode_empty"
    elif response_audio_received and audio_rms < 0.001:
        failure_stage = "audio_near_silent"

    return ProbeResult(
        base_url=base_url,
        input_audio_source="kokoro",
        input_voice=input_voice,
        health_ok=health_ok,
        voices_ok=voices_ok,
        websocket_ok=websocket_ok,
        session_updated=session_updated,
        transcript_received=transcript_received,
        response_created=response_created,
        response_text_received=response_text_received,
        response_audio_received=response_audio_received,
        response_audio_done=response_audio_done,
        voice_count=len(voices),
        selected_voice=selected_voice,
        transcript="".join(transcript_parts).strip(),
        first_response_text=first_response_text,
        full_response_text=full_response_text,
        first_error=first_error,
        failure_stage=failure_stage,
        audio_packets_received=audio_packets_received,
        audio_samples_decoded=int(decoded_audio.shape[0]),
        audio_duration_sec=audio_duration_sec,
        audio_rms=audio_rms,
        audio_peak=audio_peak,
        audio_artifact_path=audio_artifact_path,
        timings_ms=timings,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe a browser-facing voice server.")
    parser.add_argument("base_url", help="Base URL such as http://127.0.0.1:8000")
    parser.add_argument("--input-text", default=DEFAULT_INPUT_TEXT)
    parser.add_argument("--input-voice", default=DEFAULT_INPUT_VOICE)
    parser.add_argument("--timeout-sec", type=float, default=40.0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    return parser.parse_args()


async def amain() -> int:
    args = parse_args()
    result = await run_probe(
        args.base_url,
        args.input_text,
        args.input_voice,
        args.timeout_sec,
        args.artifact_dir,
    )
    payload = result.to_dict()
    print(json.dumps(payload, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if result.passed else 1


def main() -> None:
    raise SystemExit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
