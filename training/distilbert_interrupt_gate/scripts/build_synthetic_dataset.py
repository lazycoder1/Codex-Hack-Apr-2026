from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


SYSTEM_PROMPT = """You are generating supervised training rows for a DistilBERT-style
binary interruption gate used in a live investor game show.

Your job is to create JSON only.

Each output row must be a compact transcript window anchored to the provided
scenario. Some windows should clearly justify an interruption. Others should be
hard negatives that sound weak, weird, incomplete, or noisy but should not
trigger an interruption yet.

Rules:
- Keep windows short and realistic.
- Use 1 to 6 turns.
- Anchor every row in the supplied scenario and slice constraints.
- Return valid JSON with the requested number of rows.
- Do not generate persona replies.
- Do not explain the labels.
- Include ASR-style noise only when the slice asks for it.
"""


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
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--scenario", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-rows", type=int, default=5000)
    parser.add_argument("--rows-per-call", type=int, default=40)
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
    parser.add_argument("--max-output-tokens", type=int, default=7000)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


@dataclass(slots=True)
class SliceSpec:
    slice_id: str
    title: str
    row_target: int
    payload: dict[str, Any]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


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


def load_slice_specs(manifest_path: Path) -> tuple[dict[str, Any], list[SliceSpec]]:
    manifest = load_json(manifest_path)
    root = manifest_path.parent.parent
    specs: list[SliceSpec] = []
    for relative in manifest["slice_files"]:
        path = root / relative
        payload = load_json(path)
        specs.append(
            SliceSpec(
                slice_id=str(payload["slice_id"]),
                title=str(payload["title"]),
                row_target=int(payload.get("row_target", 0)),
                payload=payload,
            )
        )
    return manifest, specs


def build_user_prompt(
    *,
    scenario_text: str,
    scenario_id: str,
    slice_spec: SliceSpec,
    rows_requested: int,
) -> str:
    return json.dumps(
        {
            "task": "Generate training rows for one slice.",
            "scenario_id": scenario_id,
            "scenario_text": scenario_text,
            "slice_spec": slice_spec.payload,
            "rows_requested": rows_requested,
            "required_output_shape": {
                "rows": [
                    {
                        "example_id": "uuid-like string",
                        "slice_id": slice_spec.slice_id,
                        "scenario_id": scenario_id,
                        "window_text": "joined transcript window",
                        "turns": [
                            {
                                "speaker": "Founder",
                                "text": "utterance text",
                                "role": "human"
                            }
                        ],
                        "label_action": "interrupt|noop|support_other_investor",
                        "label_reason": "taxonomy label",
                        "label_urgency": 0,
                        "touchpoint_kind": "interrupt_touchpoint|non_interrupt_touchpoint|reinforcement_touchpoint|direct_address_reference|asr_corrupted_variant",
                        "touchpoint_span": {
                            "source_excerpt": "short excerpt from scenario",
                            "reason": "why this touchpoint matters"
                        },
                        "notes": "brief annotation",
                        "metadata": {
                            "slice_title": slice_spec.title
                        }
                    }
                ]
            }
        },
        ensure_ascii=True,
    )


def call_openai_responses(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "text": {"format": {"type": "json_object"}},
        "max_output_tokens": max_output_tokens,
        "temperature": temperature,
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

    text_chunks: list[str] = []
    for output_item in raw.get("output", []):
        for content_item in output_item.get("content", []):
            if content_item.get("type") == "output_text":
                text_chunks.append(str(content_item.get("text", "")))
    if not text_chunks and raw.get("output_text"):
        text_chunks.append(str(raw["output_text"]))
    content = "".join(text_chunks).strip()
    if not content:
        raise RuntimeError(f"OpenAI response did not include output text: {raw}")
    return raw, json.loads(content)


def normalize_rows(payload: dict[str, Any], slice_id: str, scenario_id: str) -> list[dict[str, Any]]:
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise RuntimeError(f"Expected object with 'rows' list, got: {payload}")

    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized_row = dict(row)
        normalized_row.setdefault("example_id", uuid.uuid4().hex)
        normalized_row["slice_id"] = slice_id
        normalized_row["scenario_id"] = scenario_id
        turns = normalized_row.get("turns") or []
        if isinstance(turns, list):
            normalized_turns = []
            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                speaker = str(turn.get("speaker") or "Founder")
                text = str(turn.get("text") or "").strip()
                if not text:
                    continue
                normalized_turns.append(
                    {
                        "speaker": speaker,
                        "text": text,
                        "role": str(turn.get("role") or "human"),
                    }
                )
            normalized_row["turns"] = normalized_turns
        normalized_row["window_text"] = str(normalized_row.get("window_text") or "").strip()
        normalized_row["notes"] = str(normalized_row.get("notes") or "").strip()
        normalized.append(normalized_row)
    return normalized


def main() -> int:
    load_env_from_parents()
    args = parse_args()
    manifest, specs = load_slice_specs(args.manifest)
    scenario_text = args.scenario.read_text().strip()
    scenario_id = str(manifest.get("scenario_id", "scenario"))
    target_rows = max(1, args.target_rows)

    if not args.model and not args.dry_run:
        raise SystemExit("Set --model or OPENAI_DATASET_MODEL before generating.")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key and not args.dry_run:
        raise SystemExit("OPENAI_API_KEY is not set. Use --dry-run or export the key.")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    requested_rows = sum(max(0, spec.row_target) for spec in specs)
    if requested_rows <= 0:
        raise SystemExit("Manifest did not resolve to any positive row targets.")

    scale = target_rows / requested_rows
    total_rows = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost = 0.0

    with args.output.open("w", encoding="utf-8") as handle:
        for spec in specs:
            planned_rows = max(1, round(spec.row_target * scale))
            calls = math.ceil(planned_rows / args.rows_per_call)
            if args.dry_run:
                print(
                    json.dumps(
                        {
                            "slice_id": spec.slice_id,
                            "planned_rows": planned_rows,
                            "calls": calls,
                        }
                    )
                )
                continue

            produced = 0
            for call_index in range(calls):
                remaining = planned_rows - produced
                rows_requested = min(args.rows_per_call, remaining)
                user_prompt = build_user_prompt(
                    scenario_text=scenario_text,
                    scenario_id=scenario_id,
                    slice_spec=spec,
                    rows_requested=rows_requested,
                )

                estimated_input_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_prompt)
                estimated_output_tokens = args.max_output_tokens
                estimated_cost = estimate_cost_usd(
                    estimated_input_tokens,
                    estimated_output_tokens,
                    input_price_per_1m=args.input_price_per_1m,
                    output_price_per_1m=args.output_price_per_1m,
                )
                if total_cost + estimated_cost > args.budget_usd:
                    raise SystemExit(
                        f"Stopping before slice {spec.slice_id} call {call_index + 1}: "
                        f"estimated budget {total_cost + estimated_cost:.4f} would exceed "
                        f"{args.budget_usd:.2f} USD."
                    )

                raw, parsed = call_openai_responses(
                    api_key=api_key,
                    model=args.model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_output_tokens=args.max_output_tokens,
                )
                rows = normalize_rows(parsed, spec.slice_id, scenario_id)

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
                call_cost = estimate_cost_usd(
                    input_tokens,
                    output_tokens,
                    input_price_per_1m=args.input_price_per_1m,
                    output_price_per_1m=args.output_price_per_1m,
                )

                total_input_tokens += input_tokens
                total_output_tokens += output_tokens
                total_cost += call_cost

                for row in rows[:rows_requested]:
                    handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                    total_rows += 1
                    produced += 1

                print(
                    json.dumps(
                        {
                            "slice_id": spec.slice_id,
                            "call": call_index + 1,
                            "rows_written": min(len(rows), rows_requested),
                            "total_rows": total_rows,
                            "estimated_cost_usd": round(total_cost, 6),
                        }
                    ),
                    flush=True,
                )
                time.sleep(0.2)

    if args.dry_run:
        return 0

    summary = {
        "scenario_id": scenario_id,
        "total_rows": total_rows,
        "model": args.model,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "estimated_cost_usd": round(total_cost, 6),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
