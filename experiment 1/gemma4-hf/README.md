## Gemma 4 HF

Direct Hugging Face setup for `google/gemma-4-E4B-it`.

### Files

- `.venv/`: local Python runtime
- `model/`: downloaded Hugging Face checkpoint
- `run_gemma4.py`: local prompt runner

### Download

```bash
source .venv/bin/activate
hf download google/gemma-4-E4B-it --local-dir ./model
```

### Run

```bash
source .venv/bin/activate
python run_gemma4.py --prompt "Summarize why local inference can be useful."
```

### Notes

- This uses the instruction-tuned model `google/gemma-4-E4B-it`.
- On this machine, the script prefers `mps` and falls back to CPU.
