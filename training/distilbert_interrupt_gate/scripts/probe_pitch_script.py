from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--script-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window-size", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--mode",
        choices=("line", "prefix"),
        default="line",
    )
    parser.add_argument("--prefix-step-words", type=int, default=8)
    parser.add_argument("--min-prefix-words", type=int, default=6)
    return parser.parse_args()


def build_windows(lines: list[str], window_size: int) -> list[dict]:
    windows: list[dict] = []
    for end in range(len(lines)):
        start = max(0, end - window_size + 1)
        chunk = lines[start : end + 1]
        windows.append(
            {
                "line_start": start + 1,
                "line_end": end + 1,
                "text": " ".join(chunk),
                "lines": chunk,
            }
        )
    return windows


def build_prefix_windows(
    lines: list[str],
    window_size: int,
    prefix_step_words: int,
    min_prefix_words: int,
) -> list[dict]:
    windows: list[dict] = []
    for line_index, line in enumerate(lines):
        words = line.split()
        if len(words) < min_prefix_words:
            continue
        cutoffs = list(range(min_prefix_words, len(words), prefix_step_words))
        if cutoffs[-1] != len(words):
            cutoffs.append(len(words))
        for cutoff in cutoffs:
            partial_line = " ".join(words[:cutoff]).strip()
            prefix_lines = list(lines[max(0, line_index - window_size + 1) : line_index])
            chunk = prefix_lines + [partial_line]
            windows.append(
                {
                    "line_start": max(0, line_index - window_size + 1) + 1,
                    "line_end": line_index + 1,
                    "text": " ".join(chunk),
                    "lines": chunk,
                    "prefix_words": cutoff,
                    "line_word_count": len(words),
                    "is_partial": cutoff < len(words),
                }
            )
    return windows


def main() -> int:
    args = parse_args()
    script_text = args.script_file.read_text()
    lines = [line.strip() for line in script_text.splitlines() if line.strip()]
    if args.mode == "prefix":
        windows = build_prefix_windows(
            lines,
            args.window_size,
            args.prefix_step_words,
            args.min_prefix_words,
        )
    else:
        windows = build_windows(lines, args.window_size)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    results: list[dict] = []
    for window in windows:
        encoded = tokenizer(
            window["text"],
            truncation=True,
            padding=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[0]
        interrupt_prob = float(probs[1].item())
        results.append(
            {
                **window,
                "interrupt_probability": interrupt_prob,
                "predicted_action": "interrupt" if interrupt_prob >= args.threshold else "noop",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"results": results}, indent=2))

    triggered = [row for row in results if row["predicted_action"] == "interrupt"]
    summary = {
        "windows": len(results),
        "triggered_windows": len(triggered),
        "top_triggers": sorted(triggered, key=lambda row: row["interrupt_probability"], reverse=True)[:10],
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
