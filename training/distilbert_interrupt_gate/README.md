# DistilBERT Interrupt Gate Dataset

This workspace is for building the DistilBERT-style gate that decides whether
the voice server should trigger the expensive LLM interruption path.

The gate should classify short transcript windows, not generate persona text.

## Goal

Replace blind Cerebras polling with:

1. fast rules for `stop`, `wake`, and direct address
2. DistilBERT gate for `interrupt` vs `noop` plus optional reason labels
3. Cerebras only when the gate emits `trigger_interrupt`
4. `1500ms` cooldown before the next semantic interruption check

## Folder Layout

- `scenarios/`: source pitch scripts and scenario seeds
- `schemas/`: JSON schema for one training row
- `specs/`: generation slice specs; target is 20 slices
- `scripts/`: dataset build and validation tools
- `generated/`: output JSONL datasets
- `runtime_notes.md`: serving-time integration plan

Bootstrap flow:

1. handcraft or agent-generate a few seed batches in `generated/seed_batches/`
2. merge and validate those seeds
3. use the OpenAI builder to expand them into a larger synthetic corpus
4. train a binary DistilBERT gate with the expanded corpus
5. split the expanded corpus into train/val/test files

Recommended first pass:

```bash
python training/distilbert_interrupt_gate/scripts/merge_seed_batches.py \
  --input-dir training/distilbert_interrupt_gate/generated/seed_batches \
  --output training/distilbert_interrupt_gate/generated/chorecoin_seed_v1.jsonl

python training/distilbert_interrupt_gate/scripts/expand_seed_dataset.py \
  --seed-dataset training/distilbert_interrupt_gate/generated/chorecoin_seed_v1.jsonl \
  --scenario training/distilbert_interrupt_gate/scenarios/chorecoin_pitch.txt \
  --output training/distilbert_interrupt_gate/generated/chorecoin_v1.jsonl \
  --target-rows 5000 \
  --rows-per-call 32 \
  --budget-usd 50 \
  --model YOUR_OPENAI_MODEL \
  --input-price-per-1m YOUR_CURRENT_INPUT_PRICE \
  --output-price-per-1m YOUR_CURRENT_OUTPUT_PRICE

python training/distilbert_interrupt_gate/scripts/create_dataset_splits.py \
  --dataset training/distilbert_interrupt_gate/generated/chorecoin_v1.jsonl \
  --output-dir training/distilbert_interrupt_gate/generated/splits \
  --train-ratio 0.8 \
  --val-ratio 0.1
```

## Dataset Shape

Each row should represent a short transcript window and a classifier decision.

Core labels:

- `label_action`: `interrupt` or `noop`
- `label_reason`: optional multiclass reason
- `label_urgency`: `0` to `3`

Recommended reason taxonomy:

- `none`
- `false_premise`
- `contradiction`
- `impossible_mechanism`
- `unit_economics`
- `safety_risk`
- `legal_risk`
- `ethical_risk`
- `buzzword_abuse`
- `fraud_energy`
- `reinforcement`

## OpenAI Build Flow

The dataset builder is budget-aware but does not hardcode stale model pricing.
Pass the current model and current per-million token prices at runtime.

Example:

```bash
export OPENAI_API_KEY=...
python training/distilbert_interrupt_gate/scripts/build_synthetic_dataset.py \
  --manifest training/distilbert_interrupt_gate/specs/slice_manifest.json \
  --scenario training/distilbert_interrupt_gate/scenarios/chorecoin_pitch.txt \
  --output training/distilbert_interrupt_gate/generated/chorecoin_v1.jsonl \
  --target-rows 5000 \
  --rows-per-call 40 \
  --budget-usd 50 \
  --model YOUR_OPENAI_MODEL \
  --input-price-per-1m YOUR_CURRENT_INPUT_PRICE \
  --output-price-per-1m YOUR_CURRENT_OUTPUT_PRICE
```

If no `OPENAI_API_KEY` is set, the builder can still run in `--dry-run` mode to
show the call plan and expected row counts.

## Training Plan

I am treating v1 as binary classification:

- positive class: `interrupt` and `support_other_investor`
- negative class: `noop`

The richer reason labels stay in the dataset for analysis, error slicing, and a
later multiclass head if needed.

Training flow:

```bash
python training/distilbert_interrupt_gate/scripts/train_distilbert.py \
  --dataset training/distilbert_interrupt_gate/generated/chorecoin_v1.jsonl \
  --output-dir training/distilbert_interrupt_gate/generated/model_artifacts \
  --model-name distilbert-base-uncased
```

## Assumptions

- direct-address and stop/wake rules stay outside the DistilBERT model
- the first model version is a gate, not a persona model
- every semantic slice should also produce ASR-corrupted variants
- the current target corpus is `5000` rows across `20` generation slices
