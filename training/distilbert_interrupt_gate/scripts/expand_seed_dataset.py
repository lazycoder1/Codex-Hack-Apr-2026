from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib import error, request


SYSTEM_PROMPT = """You are generating supervised training rows for a DistilBERT-style
interrupt gate in a live investor show.

You will be given:
- a source scenario pitch
- a handful of seed examples from one semantic bucket

Generate new rows that preserve the label intent but vary wording, pacing,
speaker order, and transcript corruption realistically.

Rules:
- output JSON only
- create fresh examples, do not paraphrase seed rows too closely
- keep windows short
- stay anchored to the scenario
- preserve the schema exactly
- do not generate the investor reply itself
"""

VALID_ACTIONS = {"interrupt", "noop", "support_other_investor"}
VALID_REASONS = {
    "none",
    "false_premise",
    "contradiction",
    "impossible_mechanism",
    "unit_economics",
    "safety_risk",
    "legal_risk",
    "ethical_risk",
    "buzzword_abuse",
    "fraud_energy",
    "reinforcement",
}
VALID_TOUCHPOINT_KINDS = {
    "interrupt_touchpoint",
    "non_interrupt_touchpoint",
    "reinforcement_touchpoint",
    "direct_address_reference",
    "asr_corrupted_variant",
}


def load_env_from_parents() -> None:
    cursor = Path.cwd().resolve()
    for directory in (cursor, *cursor.parents):
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-dataset", required=True, type=Path)
    parser.add_argument("--scenario", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-rows", type=int, default=5000)
    parser.add_argument("--rows-per-call", type=int, default=32)
    parser.add_argument("--budget-usd", type=float, default=50.0)
    parser.add_argument("--model", default=os.environ.get("OPENAI_DATASET_MODEL", ""))
    parser.add_argument(
        "--input-price-per-1m",
        type=float,
        default=float(os.environ.get("OPENAI_INPUT_PRICE_PER_1M", "0") or "0"),
    )
    parser.add_argument(
        "--output-price-per-1m",
        type=float,
        default=float(os.environ.get("OPENAI_OUTPUT_PRICE_PER_1M", "0") or "0"),
    )
    parser.add_argument("--max-output-tokens", type=int, default=6000)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    *,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    return (
        (input_tokens / 1_000_000.0) * input_price_per_1m
        + (output_tokens / 1_000_000.0) * output_price_per_1m
    )


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def bucket_key(row: dict[str, Any]) -> str:
    return "|".join(
        [
            str(row.get("label_action") or ""),
            str(row.get("label_reason") or ""),
            str(row.get("touchpoint_kind") or ""),
        ]
    )


def build_user_prompt(
    *,
    scenario_text: str,
    group_key: str,
    seed_examples: list[dict[str, Any]],
    rows_requested: int,
) -> str:
    return json.dumps(
        {
            "task": "Expand a seed bucket into new training rows.",
            "scenario_text": scenario_text,
            "bucket": group_key,
            "rows_requested": rows_requested,
            "seed_examples": seed_examples,
            "required_output_shape": {
                "rows": [
                    {
                        "example_id": "uuid-like string",
                        "slice_id": "seed_expansion",
                        "scenario_id": "scenario id",
                        "window_text": "joined transcript window",
                        "turns": [{"speaker": "Founder", "text": "utterance", "role": "human"}],
                        "label_action": "interrupt|noop|support_other_investor",
                        "label_reason": "taxonomy label",
                        "label_urgency": 0,
                        "touchpoint_kind": "touchpoint kind",
                        "touchpoint_span": {
                            "source_excerpt": "excerpt",
                            "reason": "why it matters"
                        },
                        "notes": "brief note",
                        "metadata": {
                            "source_bucket": group_key
                        }
                    }
                ]
            }
        },
        ensure_ascii=True,
    )


def call_openai(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
) -> tuple[dict[str, Any], str]:
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "text": {"format": {"type": "json_object"}},
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    req = request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=180) as response:
            raw = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI request failed: {exc.code} {body}") from exc

    text_parts: list[str] = []
    for output_item in raw.get("output", []):
        for content_item in output_item.get("content", []):
            if content_item.get("type") == "output_text":
                text_parts.append(str(content_item.get("text", "")))
    if not text_parts and raw.get("output_text"):
        text_parts.append(str(raw["output_text"]))
    text = "".join(text_parts).strip()
    if not text:
        raise RuntimeError(f"No output text returned: {raw}")
    return raw, text


def parse_output_payload(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def normalize_rows(payload: dict[str, Any], scenario_id: str, group_key: str) -> list[dict[str, Any]]:
    bucket_parts = group_key.split("|")
    bucket_action = bucket_parts[0] if len(bucket_parts) > 0 else "noop"
    bucket_reason = bucket_parts[1] if len(bucket_parts) > 1 else "none"
    bucket_touchpoint = bucket_parts[2] if len(bucket_parts) > 2 else "non_interrupt_touchpoint"
    rows = payload.get("rows") or []
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized_row = dict(row)
        normalized_row.setdefault("example_id", uuid.uuid4().hex)
        normalized_row["slice_id"] = str(normalized_row.get("slice_id") or "seed_expansion")
        normalized_row["scenario_id"] = str(normalized_row.get("scenario_id") or scenario_id)
        normalized_row["metadata"] = dict(normalized_row.get("metadata") or {})
        normalized_row["metadata"].setdefault("source_bucket", group_key)
        normalized_row["window_text"] = str(normalized_row.get("window_text") or "").strip()
        normalized_row["notes"] = str(normalized_row.get("notes") or "").strip()
        label_action = str(normalized_row.get("label_action") or bucket_action).strip()
        if label_action not in VALID_ACTIONS:
            label_action = bucket_action if bucket_action in VALID_ACTIONS else "noop"
        label_reason = str(normalized_row.get("label_reason") or bucket_reason).strip()
        if label_reason not in VALID_REASONS:
            label_reason = bucket_reason if bucket_reason in VALID_REASONS else "none"
        touchpoint_kind = str(normalized_row.get("touchpoint_kind") or bucket_touchpoint).strip()
        if touchpoint_kind not in VALID_TOUCHPOINT_KINDS:
            touchpoint_kind = (
                bucket_touchpoint
                if bucket_touchpoint in VALID_TOUCHPOINT_KINDS
                else "non_interrupt_touchpoint"
            )
        if label_action == "noop" and label_reason not in {"none", "reinforcement"}:
            label_reason = "none"
        if label_action == "support_other_investor":
            label_reason = "reinforcement"
            if touchpoint_kind == "interrupt_touchpoint":
                touchpoint_kind = "reinforcement_touchpoint"
        normalized_row["label_action"] = label_action
        normalized_row["label_reason"] = label_reason
        normalized_row["touchpoint_kind"] = touchpoint_kind
        normalized_turns = []
        for turn in normalized_row.get("turns") or []:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "Founder")
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            normalized_turns.append(
                {"speaker": speaker, "text": text, "role": str(turn.get("role") or "human")}
            )
        normalized_row["turns"] = normalized_turns
        normalized.append(normalized_row)
    return normalized


def main() -> int:
    load_env_from_parents()
    args = parse_args()
    random.seed(args.seed)

    if not args.model and not args.dry_run:
        raise SystemExit("Set --model or OPENAI_DATASET_MODEL before generating.")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENAI_API_KEY is not set. Use --dry-run or export the key.")

    seed_rows = load_rows(args.seed_dataset)
    scenario_text = args.scenario.read_text().strip()
    scenario_id = args.scenario.stem

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        buckets[bucket_key(row)].append(row)

    if not buckets:
        raise SystemExit("Seed dataset produced no usable buckets.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen_windows: set[str] = set()
    total_rows = 0
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    bucket_names = sorted(buckets)

    with args.output.open("w", encoding="utf-8") as handle:
        bucket_index = 0
        while total_rows < args.target_rows:
            group_key = bucket_names[bucket_index % len(bucket_names)]
            bucket_index += 1
            sample_size = min(4, len(buckets[group_key]))
            seed_examples = random.sample(buckets[group_key], k=sample_size)
            base_rows_requested = min(args.rows_per_call, args.target_rows - total_rows)
            rows_requested = base_rows_requested
            raw: dict[str, Any] | None = None
            parsed: dict[str, Any] | None = None
            estimated_input_tokens = 0
            estimated_output_tokens = args.max_output_tokens
            estimated_cost = 0.0

            for attempt in range(4):
                user_prompt = build_user_prompt(
                    scenario_text=scenario_text,
                    group_key=group_key,
                    seed_examples=seed_examples,
                    rows_requested=rows_requested,
                )
                estimated_input_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_prompt)
                estimated_cost = estimate_cost_usd(
                    estimated_input_tokens,
                    estimated_output_tokens,
                    input_price_per_1m=args.input_price_per_1m,
                    output_price_per_1m=args.output_price_per_1m,
                )
                if total_cost + estimated_cost > args.budget_usd:
                    raise SystemExit(
                        f"Stopping before exceeding budget: {total_cost + estimated_cost:.4f} > {args.budget_usd:.2f}"
                    )

                if args.dry_run:
                    print(json.dumps({"bucket": group_key, "rows_requested": rows_requested}))
                    total_rows += rows_requested
                    raw = {}
                    parsed = {"rows": []}
                    break

                try:
                    raw, text = call_openai(
                        api_key=api_key,
                        model=args.model,
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        temperature=args.temperature,
                        max_output_tokens=args.max_output_tokens,
                    )
                    parsed = parse_output_payload(text)
                    break
                except json.JSONDecodeError:
                    if rows_requested <= 4 or attempt == 3:
                        raise
                    rows_requested = max(4, rows_requested // 2)
                    print(
                        json.dumps(
                            {
                                "bucket": group_key,
                                "retry": attempt + 1,
                                "reason": "json_decode_error",
                                "reduced_rows_requested": rows_requested,
                            }
                        ),
                        flush=True,
                    )
                    time.sleep(0.5)
                    continue

            assert raw is not None
            assert parsed is not None
            rows = normalize_rows(parsed, scenario_id, group_key)

            usage = raw.get("usage") or {}
            input_tokens = int(
                usage.get("input_tokens")
                or usage.get("prompt_tokens")
                or estimated_input_tokens
            )
            output_tokens = int(
                usage.get("output_tokens")
                or usage.get("completion_tokens")
                or estimate_tokens(json.dumps(parsed))
            )
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            total_cost += estimate_cost_usd(
                input_tokens,
                output_tokens,
                input_price_per_1m=args.input_price_per_1m,
                output_price_per_1m=args.output_price_per_1m,
            )

            rows_written = 0
            for row in rows:
                window_text = str(row.get("window_text") or "").strip().lower()
                if not window_text or window_text in seen_windows:
                    continue
                seen_windows.add(window_text)
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                total_rows += 1
                rows_written += 1
                if total_rows >= args.target_rows:
                    break

            print(
                json.dumps(
                    {
                        "bucket": group_key,
                        "rows_written": rows_written,
                        "total_rows": total_rows,
                        "estimated_cost_usd": round(total_cost, 6),
                    }
                ),
                flush=True,
            )
            time.sleep(0.2)

    summary = {
        "rows": total_rows,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "estimated_cost_usd": round(total_cost, 6),
        "buckets": bucket_names,
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
