from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    action_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    touchpoint_counts: Counter[str] = Counter()
    errors: list[str] = []
    total = 0

    for line_number, line in enumerate(args.dataset.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        total += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid json: {exc}")
            continue

        action = str(row.get("label_action", ""))
        reason = str(row.get("label_reason", ""))
        window_text = str(row.get("window_text", "")).strip()
        turns = row.get("turns") or []
        touchpoint_kind = str(row.get("touchpoint_kind", ""))

        if action not in VALID_ACTIONS:
            errors.append(f"line {line_number}: invalid action {action!r}")
        if reason not in VALID_REASONS:
            errors.append(f"line {line_number}: invalid reason {reason!r}")
        if not window_text:
            errors.append(f"line {line_number}: empty window_text")
        if not isinstance(turns, list) or not turns:
            errors.append(f"line {line_number}: missing turns")
        if action == "noop" and reason != "none" and reason != "reinforcement":
            errors.append(
                f"line {line_number}: noop rows should normally use reason 'none' or 'reinforcement'"
            )

        action_counts[action] += 1
        reason_counts[reason] += 1
        touchpoint_counts[touchpoint_kind] += 1

    report = {
        "rows": total,
        "action_counts": dict(action_counts),
        "reason_counts": dict(reason_counts),
        "touchpoint_counts": dict(touchpoint_counts),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
