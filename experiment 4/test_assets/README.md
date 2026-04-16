# Experiment 4 Test Assets

This folder contains a compact reusable test set for room-control behavior around hard stop vs soft yield.

## Files

- `cases.json`: labeled text cases for hard stop, soft yield/reclaim, wake, and noop/generic interruption.
- `generate_yield_audio.py`: optional generator for local Kokoro audio assets.
- `yield_lines/`: generated WAV assets for soft-yield phrases.

## Audio Generation

The yield-line audio in this folder was generated locally with Kokoro using:

```bash
cd '/Users/gauthamgsabahit/workspace/hacks/BargeAI/experiment 4/test_assets'
uv run --with kokoro-onnx python3 generate_yield_audio.py
```

Generation details:

- model: `~/.cache/kokoro-onnx/kokoro-v1.0.onnx`
- voices: `~/.cache/kokoro-onnx/voices-v1.0.bin`
- voice preset: `af_heart`
- language: `en-us`
- output: 16-bit PCM WAV

## Case Contract

- `hard_stop`: immediate cancellation, no polite tail.
- `soft_yield`: human reclaim input such as "Hold on, let me finish." should trigger a brief handoff line such as "Okay, go on."
- `wake`: return from suppression or silence into active listening.
- `noop_or_generic_interrupt`: interruptive but not strong enough to force a yield or stop.

The JSON cases are intentionally text-first so they remain useful even when audio generation is unavailable.
