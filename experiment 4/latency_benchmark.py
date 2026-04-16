from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from openai import OpenAI


API_BASE_URL = "https://api.cerebras.ai/v1"
DEFAULT_MODEL = "gpt-oss-120b"
DEFAULT_RUNS = 20
DEFAULT_PROMPT = "Reply with one short word: ready."
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_COMPLETION_TOKENS = 64
DEFAULT_OUTPUT = Path(__file__).with_name("latency_results.json")


@dataclass
class Sample:
    run_index: int
    ok: bool
    latency_ms: float | None
    prompt: str
    model: str
    started_at: str
    first_delta: str | None = None
    error: str | None = None


def iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * pct
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[int(rank)]
    lower_value = sorted_values[lower]
    upper_value = sorted_values[upper]
    weight = rank - lower
    return lower_value + (upper_value - lower_value) * weight


def summarize(samples: list[Sample]) -> dict[str, Any]:
    latencies = [sample.latency_ms for sample in samples if sample.ok and sample.latency_ms is not None]
    failures = [sample for sample in samples if not sample.ok]

    summary: dict[str, Any] = {
        "runs_requested": len(samples),
        "runs_succeeded": len(latencies),
        "runs_failed": len(failures),
        "latency_ms": {
            "average": round(statistics.fmean(latencies), 2) if latencies else None,
            "median": round(statistics.median(latencies), 2) if latencies else None,
            "min": round(min(latencies), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
            "p90": round(percentile(latencies, 0.9), 2) if latencies else None,
            "stdev": round(statistics.stdev(latencies), 2) if len(latencies) > 1 else None,
        },
    }

    return summary


def stream_first_text_delta(
    *,
    client: OpenAI,
    model: str,
    prompt: str,
    timeout_s: float,
    reasoning_effort: str,
    max_completion_tokens: int,
) -> tuple[float, str]:
    started_at = time.perf_counter()
    first_delta: str | None = None

    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        temperature=0,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        timeout=timeout_s,
    )

    for chunk in stream:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta.content
        if not isinstance(delta, str) or not delta.strip():
            continue

        first_delta = delta
        break

    if first_delta is None:
        raise RuntimeError("No non-empty text delta arrived before stream ended")

    elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    return elapsed_ms, first_delta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Cerebras gpt-oss-120b time to first streamed text delta."
    )
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=DEFAULT_MAX_COMPLETION_TOKENS,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key:
        print("CEREBRAS_API_KEY is not set.", file=sys.stderr)
        return 2

    client = OpenAI(api_key=api_key, base_url=API_BASE_URL)
    samples: list[Sample] = []
    print(f"Running {args.runs} streamed requests against {args.model}...")
    for run_index in range(1, args.runs + 1):
        started_at = iso_now()
        try:
            latency_ms, first_delta = stream_first_text_delta(
                client=client,
                model=args.model,
                prompt=args.prompt,
                timeout_s=args.timeout,
                reasoning_effort=args.reasoning_effort,
                max_completion_tokens=args.max_completion_tokens,
            )
            sample = Sample(
                run_index=run_index,
                ok=True,
                latency_ms=round(latency_ms, 2),
                prompt=args.prompt,
                model=args.model,
                started_at=started_at,
                first_delta=first_delta,
            )
            print(f"run {run_index:02d}: {sample.latency_ms:.2f} ms | {first_delta!r}")
        except Exception as exc:
            sample = Sample(
                run_index=run_index,
                ok=False,
                latency_ms=None,
                prompt=args.prompt,
                model=args.model,
                started_at=started_at,
                error=str(exc),
            )
            print(f"run {run_index:02d}: failed | {exc}", file=sys.stderr)
        samples.append(sample)

    summary = summarize(samples)
    payload = {
        "created_at": iso_now(),
        "api_base_url": API_BASE_URL,
        "model": args.model,
        "prompt": args.prompt,
        "reasoning_effort": args.reasoning_effort,
        "max_completion_tokens": args.max_completion_tokens,
        "samples": [asdict(sample) for sample in samples],
        "summary": summary,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {args.output}")
    if summary["runs_failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
