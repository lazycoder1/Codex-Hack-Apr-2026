from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def bucket_key(row: dict) -> str:
    return "|".join(
        [
            str(row.get("label_action") or ""),
            str(row.get("label_reason") or ""),
            str(row.get("touchpoint_kind") or ""),
        ]
    )


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    test_ratio = max(0.0, 1.0 - args.train_ratio - args.val_ratio)
    if test_ratio <= 0.0:
        raise SystemExit("train_ratio + val_ratio must be less than 1.0")

    rows = load_rows(args.dataset)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[bucket_key(row)].append(row)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    for bucket_rows in buckets.values():
        random.shuffle(bucket_rows)
        n = len(bucket_rows)
        train_n = max(1, int(round(n * args.train_ratio)))
        val_n = int(round(n * args.val_ratio))
        if train_n + val_n >= n:
            val_n = max(0, n - train_n - 1)
        test_n = n - train_n - val_n
        if test_n <= 0 and n >= 3:
            test_n = 1
            if train_n > 1:
                train_n -= 1
            elif val_n > 0:
                val_n -= 1

        train_rows.extend(bucket_rows[:train_n])
        val_rows.extend(bucket_rows[train_n : train_n + val_n])
        test_rows.extend(bucket_rows[train_n + val_n : train_n + val_n + test_n])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "train.jsonl", train_rows)
    write_rows(args.output_dir / "val.jsonl", val_rows)
    write_rows(args.output_dir / "test.jsonl", test_rows)

    summary = {
        "source_rows": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
