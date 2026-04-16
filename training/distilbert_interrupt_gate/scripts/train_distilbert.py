from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--train-dataset", type=Path)
    parser.add_argument("--val-dataset", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        action = str(row.get("label_action") or "")
        text = str(row.get("window_text") or "").strip()
        if not text:
            continue
        label = 1 if action in {"interrupt", "support_other_investor"} else 0
        rows.append(
            {
                "text": text,
                "label": label,
                "label_action": action,
                "label_reason": str(row.get("label_reason") or "none"),
            }
        )
    return rows


class JsonlDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(row["label"], dtype=torch.long),
        }


class WeightedTrainer(Trainer):
    def __init__(self, *args: Any, class_weights: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        **_: Any,
    ) -> Any:
        labels = inputs["labels"]
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(logits, labels)
        if return_outputs:
            return loss, outputs
        return loss


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = float((predictions == labels).mean())

    true_positive = int(((predictions == 1) & (labels == 1)).sum())
    false_positive = int(((predictions == 1) & (labels == 0)).sum())
    false_negative = int(((predictions == 0) & (labels == 1)).sum())

    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.train_dataset is not None:
        train_rows = load_rows(args.train_dataset)
        if args.val_dataset is not None:
            val_rows = load_rows(args.val_dataset)
        else:
            random.shuffle(train_rows)
            split_index = max(1, int(len(train_rows) * (1.0 - args.val_ratio)))
            train_rows, val_rows = train_rows[:split_index], train_rows[split_index:]
    else:
        if args.dataset is None:
            raise SystemExit("Provide --dataset or --train-dataset.")
        rows = load_rows(args.dataset)
        if len(rows) < 20:
            raise SystemExit("Need at least 20 rows to train.")
        random.shuffle(rows)
        split_index = max(1, int(len(rows) * (1.0 - args.val_ratio)))
        train_rows = rows[:split_index]
        val_rows = rows[split_index:]
        if not val_rows:
            val_rows = rows[-max(1, len(rows) // 10) :]
            train_rows = rows[: len(rows) - len(val_rows)]

    if len(train_rows) < 20 or len(val_rows) < 5:
        raise SystemExit("Need at least 20 train rows and 5 validation rows to train.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
    )

    train_dataset = JsonlDataset(train_rows, tokenizer, args.max_length)
    val_dataset = JsonlDataset(val_rows, tokenizer, args.max_length)
    train_labels = [row["label"] for row in train_rows]
    negative_count = max(1, sum(1 for label in train_labels if label == 0))
    positive_count = max(1, sum(1 for label in train_labels if label == 1))
    total_count = negative_count + positive_count
    class_weights = torch.tensor(
        [
            total_count / (2 * negative_count),
            total_count / (2 * positive_count),
        ],
        dtype=torch.float32,
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
        seed=args.seed,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )

    trainer.train()
    metrics = trainer.evaluate()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    metadata = {
        "model_name": args.model_name,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "metrics": metrics,
        "positive_label_actions": ["interrupt", "support_other_investor"],
        "negative_label_actions": ["noop"],
        "class_weights": class_weights.tolist(),
        "train_dataset": str(args.train_dataset or args.dataset),
        "val_dataset": str(args.val_dataset) if args.val_dataset else None,
    }
    (args.output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
