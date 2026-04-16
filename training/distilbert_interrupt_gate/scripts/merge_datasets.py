from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    seen: set[tuple[str, str, str]] = set()
    rows_written = 0
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as handle:
        for path in args.inputs:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (
                    str(row.get("window_text", "")).strip().lower(),
                    str(row.get("label_action", "")),
                    str(row.get("label_reason", "")),
                )
                if key in seen:
                    continue
                seen.add(key)
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                rows_written += 1

    print(json.dumps({"rows_written": rows_written, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
