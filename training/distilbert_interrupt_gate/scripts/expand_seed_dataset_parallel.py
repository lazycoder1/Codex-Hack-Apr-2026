from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from expand_seed_dataset import (
    SYSTEM_PROMPT,
    bucket_key,
    build_user_prompt,
    call_openai,
    estimate_cost_usd,
    estimate_tokens,
    load_env_from_parents,
    load_rows,
    normalize_rows,
    parse_output_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-dataset", required=True, type=Path)
    parser.add_argument("--scenario", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-rows", type=int, default=1000)
    parser.add_argument("--rows-per-call", type=int, default=12)
    parser.add_argument("--budget-usd", type=float, default=50.0)
    parser.add_argument("--model", default=os.environ.get("OPENAI_DATASET_MODEL", "gpt-5.4-mini"))
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--oversubscription", type=float, default=1.5)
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
    parser.add_argument("--max-output-tokens", type=int, default=5000)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _usage_int(usage: dict[str, Any], *keys: str, fallback: int) -> int:
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return int(value)
    return fallback


def run_request(
    *,
    api_key: str,
    model: str,
    scenario_text: str,
    scenario_id: str,
    group_key: str,
    seed_examples: list[dict[str, Any]],
    rows_requested: int,
    temperature: float,
    max_output_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
    dry_run: bool,
) -> dict[str, Any]:
    local_rows_requested = rows_requested

    for attempt in range(5):
        user_prompt = build_user_prompt(
            scenario_text=scenario_text,
            group_key=group_key,
            seed_examples=seed_examples,
            rows_requested=local_rows_requested,
        )
        estimated_input_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_prompt)
        estimated_cost = estimate_cost_usd(
            estimated_input_tokens,
            max_output_tokens,
            input_price_per_1m=input_price_per_1m,
            output_price_per_1m=output_price_per_1m,
        )

        if dry_run:
            return {
                "bucket": group_key,
                "rows": [],
                "estimated_cost_usd": estimated_cost,
                "input_tokens": estimated_input_tokens,
                "output_tokens": 0,
                "rows_requested": local_rows_requested,
            }

        try:
            raw, text = call_openai(
                api_key=api_key,
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            parsed = parse_output_payload(text)
            rows = normalize_rows(parsed, scenario_id, group_key)
            usage = raw.get("usage") or {}
            input_tokens = _usage_int(
                usage,
                "input_tokens",
                "prompt_tokens",
                fallback=estimated_input_tokens,
            )
            output_tokens = _usage_int(
                usage,
                "output_tokens",
                "completion_tokens",
                fallback=estimate_tokens(json.dumps(parsed)),
            )
            actual_cost = estimate_cost_usd(
                input_tokens,
                output_tokens,
                input_price_per_1m=input_price_per_1m,
                output_price_per_1m=output_price_per_1m,
            )
            return {
                "bucket": group_key,
                "rows": rows,
                "estimated_cost_usd": estimated_cost,
                "actual_cost_usd": actual_cost,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "rows_requested": local_rows_requested,
            }
        except json.JSONDecodeError:
            if local_rows_requested <= 4 or attempt == 4:
                raise
            local_rows_requested = max(4, local_rows_requested // 2)
            time.sleep(0.5)
        except RuntimeError as exc:
            message = str(exc)
            retryable = any(code in message for code in ("429", "500", "502", "503", "504"))
            if not retryable or attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Request loop exhausted for bucket {group_key}")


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

    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in seed_rows:
        buckets.setdefault(bucket_key(row), []).append(row)

    if not buckets:
        raise SystemExit("Seed dataset produced no usable buckets.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen_windows: set[str] = set()
    total_rows = 0
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    failures = 0
    bucket_names = sorted(buckets)
    base_call_count = math.ceil(args.target_rows / max(1, args.rows_per_call))
    max_calls = max(base_call_count, math.ceil(base_call_count * args.oversubscription))

    reserved_estimated_cost = 0.0
    dispatched_calls = 0
    completed_calls = 0
    pending: dict[Any, float] = {}

    def make_job(job_index: int) -> tuple[dict[str, Any], float]:
        group_key = bucket_names[job_index % len(bucket_names)]
        sample_size = min(4, len(buckets[group_key]))
        seed_examples = random.sample(buckets[group_key], k=sample_size)
        user_prompt = build_user_prompt(
            scenario_text=scenario_text,
            group_key=group_key,
            seed_examples=seed_examples,
            rows_requested=args.rows_per_call,
        )
        estimated_input_tokens = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_prompt)
        estimated_cost = estimate_cost_usd(
            estimated_input_tokens,
            args.max_output_tokens,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
        )
        payload = {
            "api_key": api_key,
            "model": args.model,
            "scenario_text": scenario_text,
            "scenario_id": scenario_id,
            "group_key": group_key,
            "seed_examples": seed_examples,
            "rows_requested": args.rows_per_call,
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "input_price_per_1m": args.input_price_per_1m,
            "output_price_per_1m": args.output_price_per_1m,
            "dry_run": args.dry_run,
        }
        return payload, estimated_cost

    with args.output.open("w", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
            while (pending or dispatched_calls < max_calls) and total_rows < args.target_rows:
                while (
                    len(pending) < args.concurrency
                    and dispatched_calls < max_calls
                    and total_rows < args.target_rows
                ):
                    job_payload, estimated_cost = make_job(dispatched_calls)
                    if total_cost + reserved_estimated_cost + estimated_cost > args.budget_usd:
                        break
                    future = executor.submit(run_request, **job_payload)
                    pending[future] = estimated_cost
                    reserved_estimated_cost += estimated_cost
                    dispatched_calls += 1

                if not pending:
                    break

                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                for future in done:
                    estimated_cost = pending.pop(future)
                    reserved_estimated_cost -= estimated_cost
                    completed_calls += 1
                    try:
                        result = future.result()
                    except Exception as exc:
                        failures += 1
                        print(
                            json.dumps(
                                {
                                    "error": str(exc),
                                    "completed_calls": completed_calls,
                                    "failures": failures,
                                }
                            ),
                            flush=True,
                        )
                        continue

                    total_cost += float(result.get("actual_cost_usd", result["estimated_cost_usd"]))
                    total_input_tokens += int(result.get("input_tokens", 0))
                    total_output_tokens += int(result.get("output_tokens", 0))
                    rows_written = 0

                    for row in result["rows"]:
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
                                "bucket": result["bucket"],
                                "rows_requested": result["rows_requested"],
                                "rows_written": rows_written,
                                "total_rows": total_rows,
                                "completed_calls": completed_calls,
                                "dispatched_calls": dispatched_calls,
                                "estimated_cost_usd": round(total_cost, 6),
                            }
                        ),
                        flush=True,
                    )

    summary = {
        "rows": total_rows,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "estimated_cost_usd": round(total_cost, 6),
        "failures": failures,
        "model": args.model,
        "concurrency": args.concurrency,
        "max_calls": max_calls,
        "seed_dataset": str(args.seed_dataset),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
