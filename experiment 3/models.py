from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

SAMPLE_RATE = 24_000
FRAME_SIZE = 1_920
ENERGY_THRESHOLD = float(os.environ.get("EXPERIMENT3_ENERGY_THRESHOLD", "0.003"))
SILENCE_FRAMES_TO_COMMIT = int(
    os.environ.get("EXPERIMENT3_SILENCE_FRAMES_TO_COMMIT", "6")
)

DEFAULT_MODEL = os.environ.get(
    "EXPERIMENT3_OLLAMA_MODEL",
    "supergemma4-26b-uncensored:q4km",
)
DEFAULT_VOICE = os.environ.get("EXPERIMENT3_DEFAULT_VOICE", "af_sarah")
DEFAULT_SYSTEM_PROMPT = (
    "You are a sharp investor in a live pitch battle. Keep responses short, spoken, "
    "and high-energy. Prefer punchy clauses over long paragraphs."
)

OLLAMA_HTTP_URL = os.environ.get("EXPERIMENT3_OLLAMA_HTTP_URL", "http://127.0.0.1:11434")
STT_WS_URL = os.environ.get(
    "EXPERIMENT3_STT_WS_URL",
    "ws://127.0.0.1:8090/api/asr-streaming",
)
STT_HTTP_URL = os.environ.get(
    "EXPERIMENT3_STT_HTTP_URL",
    "http://127.0.0.1:8090/api/build_info",
)

VOICE_UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
VOICE_UPLOAD_DIR.mkdir(exist_ok=True)

VOICE_PRESETS = [
    {"name": "Sarah", "path_on_server": "af_sarah"},
    {"name": "Heart", "path_on_server": "af_heart"},
    {"name": "Puck", "path_on_server": "am_puck"},
    {"name": "Emma", "path_on_server": "bf_emma"},
]


class VoiceState(str, Enum):
    LISTENING = "LISTENING"
    SPEAKING = "SPEAKING"
    CANCELING = "CANCELING"
    SUPPRESSED = "SUPPRESSED"


@dataclass(slots=True)
class VoiceTurn:
    id: str
    speaker_label: str
    text: str
    source: str
    provisional: bool
    timestamp: float
    role: str = "room"
    speaker_id: str | None = None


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


class VoiceCatalogEntry(BaseModel):
    name: str | None
    comment: str
    good: bool
    instructions: dict[str, Any] | None
    source: dict[str, Any]


def random_id(prefix: str) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return prefix + "_" + "".join(random.choices(alphabet, k=21))


def make_event(event_type: str, **payload: Any) -> dict[str, Any]:
    return {"type": event_type, "event_id": random_id("event"), **payload}


def make_error(message: str, *, code: str | None = None, error_type: str = "server_error") -> dict[str, Any]:
    return make_event(
        "error",
        error={
            "type": error_type,
            "code": code,
            "message": message,
        },
    )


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
                "You are in a fast spoken guessing game about animals. "
                "Keep clues short and playful."
            )
        if kind == "quiz_show":
            return (
                "You are a sarcastic spoken quiz-show host. "
                "Keep replies sharp and easy to say aloud."
            )
    if isinstance(instructions, str):
        return instructions.strip() or DEFAULT_SYSTEM_PROMPT
    return DEFAULT_SYSTEM_PROMPT


def build_voice_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for voice in VOICE_PRESETS:
        catalog.append(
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
    return catalog


def resolve_requested_voice(voice_id: str | None) -> str:
    if voice_id is None:
        return DEFAULT_VOICE
    available = {voice["path_on_server"] for voice in VOICE_PRESETS}
    if voice_id in available:
        return voice_id
    return DEFAULT_VOICE


def now_ms() -> int:
    return int(time.time() * 1000)

