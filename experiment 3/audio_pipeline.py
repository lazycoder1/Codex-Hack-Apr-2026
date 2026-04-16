import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_VOICE = os.environ.get("EXPERIMENT3_DEFAULT_VOICE", "af_sarah")
DEFAULT_SPEED = float(os.environ.get("EXPERIMENT3_DEFAULT_SPEED", "1.0"))
DEFAULT_LANG = os.environ.get("EXPERIMENT3_DEFAULT_LANG", "en-us")
DEFAULT_SOFT_CHUNK_CHARS = int(os.environ.get("EXPERIMENT3_SOFT_CHUNK_CHARS", "80"))
DEFAULT_HARD_CHUNK_CHARS = int(os.environ.get("EXPERIMENT3_HARD_CHUNK_CHARS", "140"))


@dataclass(frozen=True, slots=True)
class PlaybackTask:
    generation_id: int
    chunk_index: int
    text: str


@dataclass
class TurnMetrics:
    prompt_started_at: float
    first_token_at: float | None = None
    first_chunk_enqueued_at: float | None = None
    first_tts_ready_at: float | None = None
    first_playback_start_at: float | None = None
    total_chunks_enqueued: int = 0
    total_chunks_played: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def mark_first_token(self) -> None:
        with self.lock:
            if self.first_token_at is None:
                self.first_token_at = time.perf_counter()

    def mark_first_chunk_enqueued(self) -> None:
        with self.lock:
            if self.first_chunk_enqueued_at is None:
                self.first_chunk_enqueued_at = time.perf_counter()
            self.total_chunks_enqueued += 1

    def mark_first_tts_ready(self) -> None:
        with self.lock:
            if self.first_tts_ready_at is None:
                self.first_tts_ready_at = time.perf_counter()

    def mark_first_playback_start(self) -> None:
        with self.lock:
            if self.first_playback_start_at is None:
                self.first_playback_start_at = time.perf_counter()
            self.total_chunks_played += 1

    def summary_ms(self) -> dict[str, float | int | None]:
        def delta_ms(timestamp: float | None) -> float | None:
            if timestamp is None:
                return None
            return round((timestamp - self.prompt_started_at) * 1000, 1)

        with self.lock:
            return {
                "time_to_first_token_ms": delta_ms(self.first_token_at),
                "time_to_first_chunk_enqueued_ms": delta_ms(self.first_chunk_enqueued_at),
                "time_to_first_tts_ready_ms": delta_ms(self.first_tts_ready_at),
                "time_to_playback_start_ms": delta_ms(self.first_playback_start_at),
                "chunks_enqueued": self.total_chunks_enqueued,
                "chunks_played": self.total_chunks_played,
            }


class StreamingChunker:
    """Incrementally cut streaming model text into speakable chunks."""

    def __init__(self, soft_limit: int = DEFAULT_SOFT_CHUNK_CHARS, hard_limit: int = DEFAULT_HARD_CHUNK_CHARS) -> None:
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
            cut = strong_matches[0].end()
            return self._take(cut)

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


def resolve_kokoro_paths(
    model_path: str | None = None,
    voices_path: str | None = None,
) -> tuple[Path, Path]:
    default_base = Path(os.path.expanduser("~/.cache/kokoro-onnx"))
    model = (
        Path(os.path.expanduser(model_path))
        if model_path
        else default_base / "kokoro-v1.0.onnx"
    )
    voices = (
        Path(os.path.expanduser(voices_path))
        if voices_path
        else default_base / "voices-v1.0.bin"
    )

    if not model.exists():
        raise FileNotFoundError(f"Kokoro model not found: {model}")
    if not voices.exists():
        raise FileNotFoundError(f"Kokoro voices not found: {voices}")

    return model, voices


def load_kokoro(model_path: Path, voices_path: Path) -> Any:
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("kokoro_onnx is required for the experiment 3 TTS path") from exc

    return Kokoro(str(model_path), str(voices_path))


def _lazy_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("sounddevice is required for the experiment 3 playback path") from exc
    return sd


class PlaybackWorker(threading.Thread):
    """Owns Kokoro synthesis and the audio device with hard cancel support."""

    def __init__(
        self,
        kokoro: Any,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = DEFAULT_SPEED,
        lang: str = DEFAULT_LANG,
    ) -> None:
        super().__init__(daemon=True)
        self.kokoro = kokoro
        self.voice = voice
        self.speed = speed
        self.lang = lang
        self.tasks: queue.Queue[PlaybackTask] = queue.Queue()
        self.shutdown_event = threading.Event()
        self.state_lock = threading.Lock()
        self.active_generation_id = 0
        self.cancelled_generation_id: int | None = None
        self.metrics_by_generation: dict[int, TurnMetrics] = {}

    def begin_generation(self, generation_id: int, metrics: TurnMetrics | None = None) -> None:
        with self.state_lock:
            self.active_generation_id = generation_id
            self.cancelled_generation_id = None
            if metrics is not None:
                self.metrics_by_generation[generation_id] = metrics
            self._drain_pending_queue()
        _lazy_sounddevice().stop()

    def enqueue(self, task: PlaybackTask) -> None:
        self.tasks.put(task)

    def cancel_active(self) -> None:
        with self.state_lock:
            self.cancelled_generation_id = self.active_generation_id
            self._drain_pending_queue()
        _lazy_sounddevice().stop()

    def close(self) -> None:
        self.shutdown_event.set()
        self.cancel_active()
        self.tasks.put(PlaybackTask(generation_id=-1, chunk_index=-1, text=""))

    def run(self) -> None:
        sd = _lazy_sounddevice()
        while not self.shutdown_event.is_set():
            task = self.tasks.get()
            if self.shutdown_event.is_set():
                break

            if not self._should_process(task.generation_id):
                continue

            metrics = self._get_metrics(task.generation_id)
            if metrics is None:
                continue

            try:
                samples, sample_rate = self._synthesize(task.text)
            except Exception as exc:  # pragma: no cover - runtime guard
                print(f"[tts] failed for chunk {task.chunk_index}: {exc}")
                continue

            metrics.mark_first_tts_ready()

            if not self._should_process(task.generation_id):
                continue

            metrics.mark_first_playback_start()
            sd.play(samples, samplerate=sample_rate)
            sd.wait()

    def _synthesize(self, text: str) -> tuple[Any, int]:
        try:
            return self.kokoro.create(
                text,
                voice=self.voice,
                speed=self.speed,
                lang=self.lang,
            )
        except TypeError:
            return self.kokoro.create(text, self.voice, self.speed)

    def _should_process(self, generation_id: int) -> bool:
        with self.state_lock:
            if generation_id != self.active_generation_id:
                return False
            if generation_id == self.cancelled_generation_id:
                return False
            return True

    def _get_metrics(self, generation_id: int) -> TurnMetrics | None:
        with self.state_lock:
            return self.metrics_by_generation.get(generation_id)

    def _drain_pending_queue(self) -> None:
        while True:
            try:
                self.tasks.get_nowait()
            except queue.Empty:
                return


__all__ = [
    "DEFAULT_HARD_CHUNK_CHARS",
    "DEFAULT_LANG",
    "DEFAULT_SOFT_CHUNK_CHARS",
    "DEFAULT_SPEED",
    "DEFAULT_VOICE",
    "PlaybackTask",
    "PlaybackWorker",
    "StreamingChunker",
    "TurnMetrics",
    "load_kokoro",
    "resolve_kokoro_paths",
]
