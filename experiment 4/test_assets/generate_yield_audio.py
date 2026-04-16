from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path.home() / ".cache" / "kokoro-onnx" / "kokoro-v1.0.onnx"
VOICES_PATH = Path.home() / ".cache" / "kokoro-onnx" / "voices-v1.0.bin"
OUTPUT_DIR = ROOT / "yield_lines"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        audio = audio.reshape(-1)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())


def main() -> None:
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise SystemExit(
            "kokoro_onnx is not installed in the active environment. "
            "Run this script with `uv run --with kokoro-onnx python3 generate_yield_audio.py`."
        ) from exc

    if not MODEL_PATH.exists():
        raise SystemExit(f"Missing Kokoro model: {MODEL_PATH}")
    if not VOICES_PATH.exists():
        raise SystemExit(f"Missing Kokoro voices: {VOICES_PATH}")

    kokoro = Kokoro(str(MODEL_PATH), str(VOICES_PATH))
    samples = [
        ("okay_go_on.wav", "Okay, go on."),
        ("fine_continue.wav", "Fine, continue."),
        ("alright_finish_it.wav", "Alright, finish it."),
    ]

    manifest: list[dict[str, object]] = []
    for filename, text in samples:
        audio, sample_rate = kokoro.create(text=text, voice="af_heart", lang="en-us")
        out_path = OUTPUT_DIR / filename
        write_wav(out_path, audio, sample_rate)
        manifest.append(
            {
                "file": filename,
                "text": text,
                "voice": "af_heart",
                "lang": "en-us",
                "model": str(MODEL_PATH),
                "voices": str(VOICES_PATH),
                "sample_rate": sample_rate,
                "format": "wav16",
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps({"generated_with": "kokoro_onnx", "assets": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(manifest)} audio files to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
