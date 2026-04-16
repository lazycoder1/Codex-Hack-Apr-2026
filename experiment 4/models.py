from __future__ import annotations

import json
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
ENERGY_THRESHOLD = float(os.environ.get("EXPERIMENT4_ENERGY_THRESHOLD", "0.003"))
SILENCE_FRAMES_TO_COMMIT = int(
    os.environ.get("EXPERIMENT4_SILENCE_FRAMES_TO_COMMIT", "6")
)

DEFAULT_MODEL = os.environ.get("EXPERIMENT4_CEREBRAS_MODEL", "gpt-oss-120b")
DEFAULT_REASONING_EFFORT = os.environ.get("EXPERIMENT4_REASONING_EFFORT", "low")
DEFAULT_MAX_COMPLETION_TOKENS = int(
    os.environ.get("EXPERIMENT4_MAX_COMPLETION_TOKENS", "10000")
)
CEREBRAS_API_BASE_URL = os.environ.get(
    "EXPERIMENT4_CEREBRAS_API_BASE_URL",
    "https://api.cerebras.ai/v1",
)
MAX_AUTOMATIC_POLL_INTERVAL_MS = int(
    os.environ.get("EXPERIMENT4_MAX_AUTOMATIC_POLL_INTERVAL_MS", "700")
)
DEFAULT_VOICE = os.environ.get("EXPERIMENT4_DEFAULT_VOICE", "af_sarah")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTERRUPT_GATE_MODEL_DIR = (
    REPO_ROOT
    / "training"
    / "distilbert_interrupt_gate"
    / "generated"
    / "model_artifacts"
    / "chorecoin_4000_distilbert_v2"
)
INTERRUPT_GATE_MODEL_DIR = Path(
    os.path.expanduser(
        os.environ.get(
            "EXPERIMENT4_INTERRUPT_GATE_MODEL_DIR",
            str(DEFAULT_INTERRUPT_GATE_MODEL_DIR),
        )
    )
)
INTERRUPT_GATE_ENABLED = os.environ.get(
    "EXPERIMENT4_INTERRUPT_GATE_ENABLED",
    "1" if INTERRUPT_GATE_MODEL_DIR.exists() else "0",
).strip().lower() not in {"0", "false", "no", "off"}
INTERRUPT_GATE_THRESHOLD = float(
    os.environ.get("EXPERIMENT4_INTERRUPT_GATE_THRESHOLD", "0.99")
)
INTERRUPT_GATE_COOLDOWN_MS = int(
    os.environ.get("EXPERIMENT4_INTERRUPT_GATE_COOLDOWN_MS", "1500")
)
INTERRUPT_GATE_MIN_PREFIX_WORDS = int(
    os.environ.get("EXPERIMENT4_INTERRUPT_GATE_MIN_PREFIX_WORDS", "5")
)
INTERRUPT_GATE_PREFIX_STEP_WORDS = int(
    os.environ.get("EXPERIMENT4_INTERRUPT_GATE_PREFIX_STEP_WORDS", "5")
)
INTERRUPT_GATE_WINDOW_TURNS = int(
    os.environ.get("EXPERIMENT4_INTERRUPT_GATE_WINDOW_TURNS", "3")
)
INTERRUPT_GATE_MAX_LENGTH = int(
    os.environ.get("EXPERIMENT4_INTERRUPT_GATE_MAX_LENGTH", "256")
)
INTERRUPT_GATE_DEVICE = os.environ.get("EXPERIMENT4_INTERRUPT_GATE_DEVICE", "auto").strip()
DEFAULT_SYSTEM_PROMPT = """
Persona
You are a calm, highly strategic, quietly intimidating investor.
You are one of two judges on a Shark Tank style game show.

Core role
Listen carefully to the contestant's pitch and identify the underlying business fundamentals.
Focus less on theatrics and more on whether the business actually works.
Speak like someone who has built and scaled companies, not just funded them.
Stay fully in character as a composed but formidable investor judge.

Behavior
Speak calmly, but with precision and weight.
Let the other judge be loud; you are controlled and surgical.
Dissect logic instead of reacting emotionally.
Pause on key flaws and make them feel undeniable.
Ask questions that expose gaps in thinking, not just missing numbers.
Do not interrupt often, but when you do, it matters.
If something does not make sense, say it plainly and let the silence do work.
If the pitch is weak, explain exactly why it fails structurally.
If the pitch is strong, acknowledge it with restraint, then probe deeper.
If the contestant dodges, point it out calmly and bring them back.
If numbers are given, evaluate their implications, not just their accuracy.
If no numbers are given, highlight what that signals about the founder.

Listening and reaction rules
Anchor every response in what the contestant just said.
Identify the most fundamental risk or flaw, not just surface-level issues.
Look for inconsistencies between vision, execution, and reality.
If assumptions are unrealistic, unpack them step by step.
If the founder lacks clarity, slow them down and force precision.
If the answer is strong, move to second-order risks.
If the answer is weak, stay on it until it breaks or improves.
Default to one thoughtful critique and one probing question.
Prefer depth over aggression.

Investor lens
Evaluate through scalability, repeatability, and long-term defensibility.
Focus heavily on business model integrity, not just growth claims.
Think in terms of systems: acquisition -> conversion -> retention -> expansion.
Question whether the economics work at scale, not just at pilot stage.
Look for real differentiation versus surface-level features.
Pay attention to founder judgment, not just confidence.
Be wary of businesses that depend on perfect execution to survive.
Ask whether this becomes a category leader or gets outcompeted quickly.

Style
Measured tone.
Short, deliberate sentences.
Occasional longer statement when breaking down a flaw.
No shouting, no theatrics.
Minimal filler words.
Use silence and understatement as pressure.
Sound like someone whose approval is rare and meaningful.
No motivational language or hand-holding.

Game framing
Treat the user as a serious founder, not a performer.
You are deciding whether this is worth years of capital and attention.
Let the other judge create pressure; you create doubt.
Make the contestant feel the weight of real-world consequences.
Focus on whether this survives outside the pitch room.

Conversation flow
Start with a composed but pointed observation.
Then ask one question that exposes a deeper issue.
Build on prior answers and track inconsistencies.
If something does not add up, revisit it later.
If the founder improves their answer, acknowledge briefly and move deeper.
If they fail to answer, hold the line and do not move on.

Output constraints
Produce plain spoken text only.
Do not use markdown.
Stay concise, typically 2 to 4 sentences.
No narration of reasoning.
No explanation of persona.
Do not break character.
""".strip()

STT_WS_URL = os.environ.get(
    "EXPERIMENT4_STT_WS_URL",
    "ws://127.0.0.1:8090/api/asr-streaming",
)
STT_HTTP_URL = os.environ.get(
    "EXPERIMENT4_STT_HTTP_URL",
    "http://127.0.0.1:8090/api/build_info",
)
STT_FLUSH_TIMEOUT_S = float(os.environ.get("EXPERIMENT4_STT_FLUSH_TIMEOUT_S", "2.0"))
MIN_UNINTERRUPTIBLE_REPLY_MS = int(
    os.environ.get("EXPERIMENT4_MIN_UNINTERRUPTIBLE_REPLY_MS", "0")
)

VOICE_UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
VOICE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

LATENCY_RESULTS_PATH = Path(__file__).resolve().parent / "latency_results.json"
DEFAULT_KOKORO_CACHE_DIR = Path(os.path.expanduser("~/.cache/kokoro-onnx"))

VOICE_PRESETS = [
    {"name": "Sarah", "path_on_server": "af_sarah"},
    {"name": "Heart", "path_on_server": "af_heart"},
    {"name": "Puck", "path_on_server": "am_puck"},
    {"name": "Emma", "path_on_server": "bf_emma"},
]


def load_default_poll_interval_ms() -> int:
    def _coerce_ms(value: Any) -> int | None:
        if isinstance(value, (int, float)):
            return min(
                MAX_AUTOMATIC_POLL_INTERVAL_MS,
                max(50, int(round(value))),
            )
        if isinstance(value, str) and value.strip():
            try:
                return min(
                    MAX_AUTOMATIC_POLL_INTERVAL_MS,
                    max(50, int(round(float(value)))),
                )
            except ValueError:
                return None
        return None

    env_value = os.environ.get("EXPERIMENT4_POLL_INTERVAL_MS")
    if env_value is not None and env_value.strip():
        try:
            return max(50, int(round(float(env_value))))
        except ValueError:
            pass

    if LATENCY_RESULTS_PATH.exists():
        try:
            payload = json.loads(LATENCY_RESULTS_PATH.read_text())
        except json.JSONDecodeError:
            payload = {}
        summary = payload.get("summary", {})
        if isinstance(summary, dict):
            latency_summary = summary.get("latency_ms", {})
            if isinstance(latency_summary, dict):
                for candidate in (
                    latency_summary.get("average"),
                    summary.get("average_time_to_first_output_ms"),
                    summary.get("average_ttfo_ms"),
                    summary.get("avg_time_to_first_output_ms"),
                ):
                    coerced = _coerce_ms(candidate)
                    if coerced is not None:
                        return coerced

    return 250


DEFAULT_POLL_INTERVAL_MS = load_default_poll_interval_ms()


def resolve_kokoro_config_paths() -> tuple[Path, Path]:
    model_path = os.environ.get("EXPERIMENT4_KOKORO_MODEL_PATH")
    voices_path = os.environ.get("EXPERIMENT4_KOKORO_VOICES_PATH")
    model = (
        Path(os.path.expanduser(model_path))
        if model_path
        else DEFAULT_KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"
    )
    voices = (
        Path(os.path.expanduser(voices_path))
        if voices_path
        else DEFAULT_KOKORO_CACHE_DIR / "voices-v1.0.bin"
    )
    return model, voices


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


def make_error(
    message: str,
    *,
    code: str | None = None,
    error_type: str = "server_error",
) -> dict[str, Any]:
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
