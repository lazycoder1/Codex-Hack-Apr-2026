import os
import re
from pathlib import Path
from typing import Any


DEFAULT_SOFT_CHUNK_CHARS = int(os.environ.get("EXPERIMENT4_SOFT_CHUNK_CHARS", "80"))
DEFAULT_HARD_CHUNK_CHARS = int(os.environ.get("EXPERIMENT4_HARD_CHUNK_CHARS", "140"))


class StreamingChunker:
    """Incrementally cut streaming model text into short spoken chunks."""

    def __init__(
        self,
        soft_limit: int = DEFAULT_SOFT_CHUNK_CHARS,
        hard_limit: int = DEFAULT_HARD_CHUNK_CHARS,
    ) -> None:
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
        raise RuntimeError("kokoro_onnx is required for the experiment 4 TTS path") from exc

    return Kokoro(str(model_path), str(voices_path))
