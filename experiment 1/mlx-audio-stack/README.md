## MLX Audio Local Stack

Apple-silicon-native local speech stack using:

- `mlx-audio` for Kokoro TTS and Whisper STT
- `ollama` for the local LLM
- `gemma4:e4b` as the Ollama model
- `gemma4:26b` as the larger Ollama model
- `Jiunsong/supergemma4-26b-uncensored-gguf-v2` as an alternate local GGUF model

### Layout

- `.venv/`: local Python environment for MLX Audio
- `models/`: downloaded GGUF assets for local Ollama imports
- `output/`: generated audio and transcripts
- `start_mlx_audio_server.sh`: starts the OpenAI-compatible MLX Audio API
- `generate_kokoro_sample.sh`: generates a Kokoro sample wav file
- `download_gemma_e4b_fast.sh`: pulls the fastest practical E4B Gemma-family variant via Ollama
- `download_mlx_gemma_e4b_fast.sh`: installs `mlx-lm` and downloads an Apple-silicon-optimized MLX E4B model
- `download_supergemma4_26b_uncensored_q4km.sh`: downloads the SuperGemma GGUF from Hugging Face
- `transcribe_sample.sh`: transcribes an audio file with Whisper
- `start_ollama_gemma3n_e4b.sh`: checks/pulls and runs `gemma4:e4b`
- `start_ollama_gemma4_26b.sh`: checks/pulls and runs `gemma4:26b`
- `start_ollama_supergemma4_26b_uncensored_q4km.sh`: imports the downloaded GGUF into Ollama and runs it

### Start the MLX Audio API

```bash
./start_mlx_audio_server.sh
```

Default endpoint: `http://127.0.0.1:8001`

### Generate a Kokoro sample

```bash
./generate_kokoro_sample.sh "Hello from Kokoro on Apple Silicon."
```

Default output: `output/kokoro_sample_000.wav`

### Transcribe an audio file

```bash
./transcribe_sample.sh /absolute/path/to/audio.wav
```

Default output: `output/transcript.txt`

### Run Gemma locally in Ollama

```bash
./start_ollama_gemma3n_e4b.sh
```

That launches:

```bash
ollama run gemma4:e4b
```

### Download a faster E4B variant

Default fast option:

```bash
./download_gemma_e4b_fast.sh
```

That pulls:

```bash
ollama pull batiai/gemma4-e4b
```

Optional alternatives:

```bash
./download_gemma_e4b_fast.sh batiai/gemma4-e4b:q6
./download_gemma_e4b_fast.sh gemma4:e4b
./download_gemma_e4b_fast.sh gemma3n:e4b
```

### Download an MLX-optimized E4B model

Default MLX option:

```bash
./download_mlx_gemma_e4b_fast.sh
```

That installs `mlx-lm` into a local virtualenv and downloads:

```bash
mlx-community/gemma-4-e4b-it-OptiQ-4bit
```

Then run:

```bash
source .venv-mlx-lm/bin/activate
mlx_lm.chat --model mlx-community/gemma-4-e4b-it-OptiQ-4bit
```

### Run Gemma 4 26B locally in Ollama

```bash
./start_ollama_gemma4_26b.sh
```

That launches:

```bash
ollama run gemma4:26b
```

### Run SuperGemma 4 26B GGUF in Ollama

Download the GGUF first:

```bash
./download_supergemma4_26b_uncensored_q4km.sh
```

Then run:

```bash
./start_ollama_supergemma4_26b_uncensored_q4km.sh
```

That imports the local GGUF into Ollama as:

```bash
ollama run supergemma4-26b-uncensored:q4km
```

### Notes

- The first TTS/STT run downloads the model weights from Hugging Face.
- The first Gemma run downloads the Ollama model if it is not already present.
- `batiai/gemma4-e4b` is the fastest E4B-style Ollama option I found during web search; its Ollama page claims a 5.0 GB `q4` model and roughly 2x the speed of official `gemma4:e4b` on Apple Silicon Macs.
- `mlx-community/gemma-4-e4b-it-OptiQ-4bit` is the best MLX-specific E4B option I found; its Hugging Face page describes it as Apple-Silicon-targeted OptiQ mixed-precision quantization in MLX format, with a 6.32 GB 4-bit model.
- `gemma4:26b` is roughly an 18 GB Ollama download and is appropriate for this machine's 32 GB unified memory.
- `supergemma4-26b-uncensored-fast-v2-Q4_K_M.gguf` is roughly a 16.8 GB download and is set up here as a local Ollama import rather than a registry model pull.
- The downloader script forces `HF_HUB_DISABLE_XET=1` because Xet currently returns `416 Range Not Satisfiable` for this repo on this machine.
- `mlx-audio` documents Kokoro support via `mlx-community/Kokoro-82M-bf16`.
