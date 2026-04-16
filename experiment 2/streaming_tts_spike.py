from __future__ import annotations

import argparse
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sounddevice as sd
from kokoro_onnx import Kokoro
from openai import OpenAI

DEFAULT_MODEL = os.environ.get("EXPERIMENT2_LLM_MODEL", "gpt-oss-120b")
DEFAULT_LLM_BASE_URL = os.environ.get(
    "EXPERIMENT2_LLM_BASE_URL", "https://api.cerebras.ai/v1"
)
DEFAULT_LLM_API_KEY = os.environ.get("EXPERIMENT2_LLM_API_KEY") or os.environ.get(
    "CEREBRAS_API_KEY"
)
DEFAULT_VOICE = "af_sarah"
DEFAULT_SPEED = 1.0
DEFAULT_LANG = "en-us"
DEFAULT_SYSTEM_PROMPT = (
    "You are a sharp investor in a live pitch battle. Keep answers spoken, short, "
    "high-energy, and easy to say out loud. Prefer punchy clauses over long paragraphs."
)


@dataclass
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
                "time_to_first_chunk_enqueued_ms": delta_ms(
                    self.first_chunk_enqueued_at
                ),
                "time_to_first_tts_ready_ms": delta_ms(self.first_tts_ready_at),
                "time_to_playback_start_ms": delta_ms(self.first_playback_start_at),
                "chunks_enqueued": self.total_chunks_enqueued,
                "chunks_played": self.total_chunks_played,
            }


class StreamingChunker:
    """Incrementally cut LLM text into speakable chunks."""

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


class PlaybackWorker(threading.Thread):
    def __init__(
        self,
        kokoro: Kokoro,
        *,
        voice: str,
        speed: float,
        lang: str,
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

    def begin_generation(self, generation_id: int, metrics: TurnMetrics) -> None:
        with self.state_lock:
            self.active_generation_id = generation_id
            self.cancelled_generation_id = None
            self.metrics_by_generation[generation_id] = metrics
            self._drain_pending_queue()
        sd.stop()

    def enqueue(self, task: PlaybackTask) -> None:
        self.tasks.put(task)

    def cancel_active(self) -> None:
        with self.state_lock:
            self.cancelled_generation_id = self.active_generation_id
            self._drain_pending_queue()
        sd.stop()

    def close(self) -> None:
        self.shutdown_event.set()
        self.cancel_active()
        self.tasks.put(PlaybackTask(generation_id=-1, chunk_index=-1, text=""))

    def run(self) -> None:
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
            except Exception as exc:
                print(f"\n[tts] failed for chunk {task.chunk_index}: {exc}")
                continue

            metrics.mark_first_tts_ready()

            if not self._should_process(task.generation_id):
                continue

            metrics.mark_first_playback_start()
            print(f"\n[tts] chunk {task.chunk_index}: {task.text}")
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


def resolve_kokoro_paths(
    model_path: str | None,
    voices_path: str | None,
) -> tuple[Path, Path]:
    default_base = Path(os.path.expanduser("~/.cache/kokoro-onnx"))
    model = Path(os.path.expanduser(model_path)) if model_path else default_base / "kokoro-v1.0.onnx"
    voices = Path(os.path.expanduser(voices_path)) if voices_path else default_base / "voices-v1.0.bin"

    if not model.exists():
        raise FileNotFoundError(f"Kokoro model not found: {model}")
    if not voices.exists():
        raise FileNotFoundError(f"Kokoro voices not found: {voices}")

    return model, voices


def load_kokoro(model_path: Path, voices_path: Path) -> Kokoro:
    return Kokoro(str(model_path), str(voices_path))


def build_messages(
    conversation: list[dict[str, str]],
    user_prompt: str,
    system_prompt: str | None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(conversation)
    messages.append({"role": "user", "content": user_prompt})
    return messages


def extract_chunk_text(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(
            chunk.get("choices", [{}])[0].get("delta", {}).get("content", "") or ""
        )

    choices = getattr(chunk, "choices", None)
    if choices:
        delta = getattr(choices[0], "delta", None)
        if delta is not None:
            return str(getattr(delta, "content", "") or "")

    return ""


def print_latency_summary(metrics: TurnMetrics) -> None:
    summary = metrics.summary_ms()
    print("\n[latency]")
    for key, value in summary.items():
        print(f"  {key}: {value}")


def wait_for_first_audio_mark(metrics: TurnMetrics, timeout_ms: int) -> None:
    deadline = time.perf_counter() + (timeout_ms / 1000)
    while time.perf_counter() < deadline:
        summary = metrics.summary_ms()
        if summary["chunks_enqueued"] == 0:
            return
        if summary["time_to_first_tts_ready_ms"] is not None:
            return
        time.sleep(0.01)


def run_interactive_chat(args: argparse.Namespace) -> None:
    if not args.api_key:
        raise RuntimeError(
            "Set EXPERIMENT2_LLM_API_KEY or CEREBRAS_API_KEY before running this spike."
        )

    model_path, voices_path = resolve_kokoro_paths(
        args.kokoro_model_path,
        args.kokoro_voices_path,
    )
    llm_client = OpenAI(api_key=args.api_key, base_url=args.base_url.rstrip("/"))
    kokoro = load_kokoro(model_path, voices_path)
    playback = PlaybackWorker(
        kokoro,
        voice=args.voice,
        speed=args.speed,
        lang=args.lang,
    )
    playback.start()

    conversation: list[dict[str, str]] = []
    generation_id = 0

    print("OpenAI-compatible LLM -> Kokoro streaming spike ready.")
    print("Commands: /stop, /clear, /quit")

    try:
        while True:
            prompt = input("\nYou: ").strip()
            if not prompt:
                continue
            if prompt == "/quit":
                break
            if prompt == "/stop":
                playback.cancel_active()
                continue
            if prompt == "/clear":
                conversation.clear()
                playback.cancel_active()
                print("Conversation cleared.")
                continue

            generation_id += 1
            metrics = TurnMetrics(prompt_started_at=time.perf_counter())
            playback.begin_generation(generation_id, metrics)

            messages = build_messages(conversation, prompt, args.system_prompt)
            chunker = StreamingChunker(
                soft_limit=args.soft_chunk_chars,
                hard_limit=args.hard_chunk_chars,
            )

            print("LLM:", end=" ", flush=True)
            full_response_parts: list[str] = []
            chunk_index = 0

            stream = llm_client.chat.completions.create(
                model=args.model,
                messages=messages,
                stream=True,
            )

            for chunk in stream:
                token_text = extract_chunk_text(chunk)
                if not token_text:
                    continue

                metrics.mark_first_token()
                full_response_parts.append(token_text)
                print(token_text, end="", flush=True)

                for speakable_chunk in chunker.add(token_text):
                    if not speakable_chunk.strip():
                        continue
                    chunk_index += 1
                    metrics.mark_first_chunk_enqueued()
                    playback.enqueue(
                        PlaybackTask(
                            generation_id=generation_id,
                            chunk_index=chunk_index,
                            text=speakable_chunk,
                        )
                    )

            for speakable_chunk in chunker.flush():
                if not speakable_chunk.strip():
                    continue
                chunk_index += 1
                metrics.mark_first_chunk_enqueued()
                playback.enqueue(
                    PlaybackTask(
                        generation_id=generation_id,
                        chunk_index=chunk_index,
                        text=speakable_chunk,
                    )
                )

            full_response = "".join(full_response_parts).strip()
            conversation.append({"role": "user", "content": prompt})
            conversation.append({"role": "assistant", "content": full_response})
            print()
            wait_for_first_audio_mark(metrics, timeout_ms=args.latency_wait_ms)
            print_latency_summary(metrics)
    finally:
        playback.close()
        playback.join(timeout=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive OpenAI-compatible LLM -> Kokoro streaming TTS spike."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--api-key", default=DEFAULT_LLM_API_KEY)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    parser.add_argument("--lang", default=DEFAULT_LANG)
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt to prepend on every request.",
    )
    parser.add_argument("--soft-chunk-chars", type=int, default=80)
    parser.add_argument("--hard-chunk-chars", type=int, default=140)
    parser.add_argument("--latency-wait-ms", type=int, default=1200)
    parser.add_argument(
        "--kokoro-model-path",
        default=os.environ.get("KOKORO_MODEL_PATH"),
    )
    parser.add_argument(
        "--kokoro-voices-path",
        default=os.environ.get("KOKORO_VOICES_PATH"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_interactive_chat(args)


if __name__ == "__main__":
    main()
