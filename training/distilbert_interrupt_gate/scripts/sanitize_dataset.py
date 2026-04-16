from __future__ import annotations

import argparse
import json
from pathlib import Path

from expand_seed_dataset import VALID_ACTIONS, VALID_REASONS, VALID_TOUCHPOINT_KINDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def normalize_row(row: dict) -> dict:
    metadata = dict(row.get("metadata") or {})
    source_bucket = str(metadata.get("source_bucket") or "")
    bucket_parts = source_bucket.split("|")
    bucket_action = bucket_parts[0] if len(bucket_parts) > 0 else "noop"
    bucket_reason = bucket_parts[1] if len(bucket_parts) > 1 else "none"
    bucket_touchpoint = bucket_parts[2] if len(bucket_parts) > 2 else "non_interrupt_touchpoint"

    label_action = str(row.get("label_action") or bucket_action).strip()
    if label_action not in VALID_ACTIONS:
        label_action = bucket_action if bucket_action in VALID_ACTIONS else "noop"

    label_reason = str(row.get("label_reason") or bucket_reason).strip()
    if label_reason not in VALID_REASONS:
        label_reason = bucket_reason if bucket_reason in VALID_REASONS else "none"

    touchpoint_kind = str(row.get("touchpoint_kind") or bucket_touchpoint).strip()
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

    row["label_action"] = label_action
    row["label_reason"] = label_reason
    row["touchpoint_kind"] = touchpoint_kind
    row["metadata"] = metadata
    return row


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for line in args.input.read_text().splitlines():
            if not line.strip():
                continue
            row = normalize_row(json.loads(line))
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            rows_written += 1
    print(json.dumps({"rows_written": rows_written, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
