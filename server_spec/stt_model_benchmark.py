from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download
from kokoro_onnx import Kokoro
import mlx.core as mx
import mlx.nn as nn
from moshi_mlx import models, utils
import rustymimi
import sentencepiece
import sphn

SAMPLE_RATE = 24_000
KOKORO_MODEL = Path.home() / ".cache" / "kokoro-onnx" / "kokoro-v1.0.onnx"
KOKORO_VOICES = Path.home() / ".cache" / "kokoro-onnx" / "voices-v1.0.bin"
DEFAULT_OUTPUT_PATH = Path("server_spec/results/stt_model_benchmark.json")
DEFAULT_KYUTAI_REPO = "kyutai/stt-1b-en_fr-mlx"
DEFAULT_WHISPER_MODEL = "tiny"
DEFAULT_VOICES = ("af_sarah", "af_heart", "am_puck")
WARMUP_TEXT = "This is a warmup sample for the speech recognizer."
BENCHMARK_TEXTS = (
    "Hello there can you hear me clearly",
    "Please cancel active speech as soon as the user starts talking and wait for the next request",
    "Kyutai Whisper Kokoro and Ollama are all running locally on this machine today",
    "We are benchmarking speech recognition on clean synthetic English audio before adding background noise",
)


@dataclass
class SampleSpec:
    sample_id: str
    voice: str
    text: str
    audio_path: str
    duration_sec: float


@dataclass
class SampleResult:
    transcript: str
    latency_sec: float
    wer: float
    edit_distance: int
    ref_words: int


@dataclass
class ModelSummary:
    label: str
    load_sec: float
    warmup_sec: float
    total_inference_sec: float
    mean_inference_sec: float
    median_inference_sec: float
    total_audio_sec: float
    rtf: float
    corpus_wer: float
    mean_sample_wer: float
    median_sample_wer: float


def normalize_text(text: str) -> str:
    lowered = text.lower()
    lowered = lowered.replace("’", "'")
    lowered = re.sub(r"[^a-z0-9' ]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def word_error_stats(reference: str, hypothesis: str) -> tuple[float, int, int]:
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()

    rows = len(ref_words) + 1
    cols = len(hyp_words) + 1
    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    edits = dp[-1][-1]
    ref_count = max(len(ref_words), 1)
    return edits / ref_count, edits, len(ref_words)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def load_kokoro() -> Kokoro:
    if not KOKORO_MODEL.exists():
        raise FileNotFoundError(f"Kokoro model not found: {KOKORO_MODEL}")
    if not KOKORO_VOICES.exists():
        raise FileNotFoundError(f"Kokoro voices not found: {KOKORO_VOICES}")
    return Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))


def synthesize_audio(kokoro: Kokoro, text: str, voice: str) -> np.ndarray:
    try:
        samples, sample_rate = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
    except TypeError:
        samples, sample_rate = kokoro.create(text, voice, 1.0)
    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(f"Unexpected Kokoro sample rate {sample_rate}")
    return np.asarray(samples, dtype=np.float32)


def hf_get(path_or_hf: str) -> str:
    if path_or_hf.startswith("hf://"):
        parts = path_or_hf[5:].split("/")
        repo_name = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
        return hf_hub_download(repo_name, filename)
    return path_or_hf


class WhisperTinyRunner:
    def __init__(self, model_name: str) -> None:
        started = time.perf_counter()
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        self.load_sec = time.perf_counter() - started

    def transcribe(self, audio_path: Path) -> tuple[str, float]:
        started = time.perf_counter()
        segments, _info = self.model.transcribe(
            str(audio_path),
            language="en",
            beam_size=1,
            condition_on_previous_text=False,
        )
        transcript = "".join(segment.text for segment in segments).strip()
        return transcript, time.perf_counter() - started


class KyutaiMLXRunner:
    def __init__(self, hf_repo: str) -> None:
        started = time.perf_counter()

        config_path = hf_hub_download(hf_repo, "config.json")
        with open(config_path, "r", encoding="utf-8") as fh:
            config_dict = json.load(fh)

        self.stt_config = config_dict.get("stt_config", None)
        self.mimi_weights = hf_get(hf_hub_download(hf_repo, config_dict["mimi_name"]))
        moshi_name = config_dict.get("moshi_name", "model.safetensors")
        self.moshi_weights = hf_get(hf_hub_download(hf_repo, moshi_name))
        tokenizer_path = hf_get(hf_hub_download(hf_repo, config_dict["tokenizer_name"]))

        lm_config = models.LmConfig.from_config_dict(config_dict)
        self.model = models.Lm(lm_config)
        self.model.set_dtype(mx.bfloat16)

        if self.moshi_weights.endswith(".q4.safetensors"):
            nn.quantize(self.model, bits=4, group_size=32)
        elif self.moshi_weights.endswith(".q8.safetensors"):
            nn.quantize(self.model, bits=8, group_size=64)

        self.model.load_weights(self.moshi_weights, strict=True)
        self.text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_path)  # type: ignore[arg-type]

        generated_codebooks = lm_config.generated_codebooks
        other_codebooks = lm_config.other_codebooks
        mimi_codebooks = max(generated_codebooks, other_codebooks)
        self.other_codebooks = other_codebooks
        self.generated_codebooks = generated_codebooks
        self.audio_tokenizer = rustymimi.Tokenizer(
            self.mimi_weights,
            num_codebooks=mimi_codebooks,
        )

        self.condition_tensor = None
        if self.model.condition_provider is not None:
            self.condition_tensor = self.model.condition_provider.condition_tensor(
                "description",
                "very_good",
            )

        self.model.warmup(self.condition_tensor)
        self.load_sec = time.perf_counter() - started

    def transcribe(self, audio_path: Path, temp: float = 0.0) -> tuple[str, float]:
        pcm, _sample_rate = sphn.read(audio_path, sample_rate=SAMPLE_RATE)
        if self.stt_config is not None:
            pad_right = int((self.stt_config.get("audio_delay_seconds", 0.0) + 1.0) * SAMPLE_RATE)
            pad_left = int(self.stt_config.get("audio_silence_prefix_seconds", 0.0) * SAMPLE_RATE)
            pcm = np.pad(pcm, pad_width=[(0, 0), (pad_left, pad_right)], mode="constant")

        steps = np.shape(pcm)[-1] // 1920
        gen = models.LmGen(
            model=self.model,
            max_steps=steps,
            text_sampler=utils.Sampler(top_k=25, temp=temp),
            audio_sampler=utils.Sampler(top_k=250, temp=temp),
            cfg_coef=1.0,
            check=False,
        )

        parts: list[str] = []
        started = time.perf_counter()
        for idx in range(steps):
            pcm_data = pcm[:, idx * 1920 : (idx + 1) * 1920]
            other_audio_tokens = self.audio_tokenizer.encode_step(pcm_data[None, 0:1])
            other_audio_tokens = mx.array(other_audio_tokens).transpose(0, 2, 1)[
                :, :, : self.other_codebooks
            ]
            text_token = gen.step(other_audio_tokens[0], self.condition_tensor)[0].item()
            if text_token not in (0, 3):
                piece = self.text_tokenizer.id_to_piece(text_token)  # type: ignore[arg-type]
                parts.append(piece.replace("▁", " "))

        transcript = "".join(parts)
        transcript = re.sub(r"\s+", " ", transcript).strip()
        return transcript, time.perf_counter() - started


def build_dataset(audio_dir: Path) -> list[SampleSpec]:
    kokoro = load_kokoro()
    audio_dir.mkdir(parents=True, exist_ok=True)
    samples: list[SampleSpec] = []
    index = 0

    for voice in DEFAULT_VOICES:
        for text in BENCHMARK_TEXTS:
            audio = synthesize_audio(kokoro, text, voice)
            sample_id = f"sample_{index:02d}"
            audio_path = audio_dir / f"{sample_id}_{voice}.wav"
            write_wav(audio_path, audio)
            samples.append(
                SampleSpec(
                    sample_id=sample_id,
                    voice=voice,
                    text=text,
                    audio_path=str(audio_path),
                    duration_sec=len(audio) / SAMPLE_RATE,
                )
            )
            index += 1

    return samples


def run_benchmark(
    output_path: Path,
    whisper_model_name: str,
    kyutai_repo: str,
) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    audio_dir = output_path.parent / "stt_model_benchmark_audio"
    samples = build_dataset(audio_dir)
    total_audio_sec = sum(sample.duration_sec for sample in samples)

    whisper_runner = WhisperTinyRunner(whisper_model_name)
    warmup_path = audio_dir / "warmup.wav"
    write_wav(warmup_path, synthesize_audio(load_kokoro(), WARMUP_TEXT, DEFAULT_VOICES[0]))
    _, whisper_warmup_sec = whisper_runner.transcribe(warmup_path)

    kyutai_runner = KyutaiMLXRunner(kyutai_repo)
    _, kyutai_warmup_sec = kyutai_runner.transcribe(warmup_path)

    whisper_results: dict[str, SampleResult] = {}
    kyutai_results: dict[str, SampleResult] = {}

    for sample in samples:
        sample_path = Path(sample.audio_path)

        whisper_transcript, whisper_latency = whisper_runner.transcribe(sample_path)
        whisper_wer, whisper_edits, whisper_ref_words = word_error_stats(sample.text, whisper_transcript)
        whisper_results[sample.sample_id] = SampleResult(
            transcript=whisper_transcript,
            latency_sec=whisper_latency,
            wer=whisper_wer,
            edit_distance=whisper_edits,
            ref_words=whisper_ref_words,
        )

        kyutai_transcript, kyutai_latency = kyutai_runner.transcribe(sample_path)
        kyutai_wer, kyutai_edits, kyutai_ref_words = word_error_stats(sample.text, kyutai_transcript)
        kyutai_results[sample.sample_id] = SampleResult(
            transcript=kyutai_transcript,
            latency_sec=kyutai_latency,
            wer=kyutai_wer,
            edit_distance=kyutai_edits,
            ref_words=kyutai_ref_words,
        )

    whisper_summary = summarize_results(
        label=f"faster-whisper-{whisper_model_name}",
        load_sec=whisper_runner.load_sec,
        warmup_sec=whisper_warmup_sec,
        total_audio_sec=total_audio_sec,
        results=list(whisper_results.values()),
    )
    kyutai_summary = summarize_results(
        label=kyutai_repo,
        load_sec=kyutai_runner.load_sec,
        warmup_sec=kyutai_warmup_sec,
        total_audio_sec=total_audio_sec,
        results=list(kyutai_results.values()),
    )

    payload = {
        "created_at": started_at,
        "sample_rate": SAMPLE_RATE,
        "dataset": [asdict(sample) for sample in samples],
        "models": {
            "whisper_tiny": asdict(whisper_summary),
            "kyutai_mlx": asdict(kyutai_summary),
        },
        "samples": [
            {
                **asdict(sample),
                "whisper_tiny": asdict(whisper_results[sample.sample_id]),
                "kyutai_mlx": asdict(kyutai_results[sample.sample_id]),
            }
            for sample in samples
        ],
    }
    return payload


def summarize_results(
    label: str,
    load_sec: float,
    warmup_sec: float,
    total_audio_sec: float,
    results: list[SampleResult],
) -> ModelSummary:
    latencies = [result.latency_sec for result in results]
    wers = [result.wer for result in results]
    total_inference_sec = sum(latencies)
    total_edits = sum(result.edit_distance for result in results)
    total_ref_words = max(sum(result.ref_words for result in results), 1)

    return ModelSummary(
        label=label,
        load_sec=load_sec,
        warmup_sec=warmup_sec,
        total_inference_sec=total_inference_sec,
        mean_inference_sec=statistics.mean(latencies),
        median_inference_sec=statistics.median(latencies),
        total_audio_sec=total_audio_sec,
        rtf=total_inference_sec / max(total_audio_sec, 1e-9),
        corpus_wer=total_edits / total_ref_words,
        mean_sample_wer=statistics.mean(wers),
        median_sample_wer=statistics.median(wers),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Kyutai STT MLX against faster-whisper tiny on Kokoro-generated audio."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Where to write the JSON summary.",
    )
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_WHISPER_MODEL,
        help="Whisper model name for faster-whisper.",
    )
    parser.add_argument(
        "--kyutai-repo",
        default=DEFAULT_KYUTAI_REPO,
        help="Hugging Face repo for the Kyutai MLX STT model.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = run_benchmark(
        output_path=args.output,
        whisper_model_name=args.whisper_model,
        kyutai_repo=args.kyutai_repo,
    )
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["models"], indent=2))
    print(f"Wrote benchmark results to {args.output}")


if __name__ == "__main__":
    main()
