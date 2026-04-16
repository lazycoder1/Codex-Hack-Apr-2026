from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from audio_pipeline import load_kokoro, resolve_kokoro_paths
from interrupt_gate import InterruptGate
from models import (
    CEREBRAS_API_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_POLL_INTERVAL_MS,
    INTERRUPT_GATE_DEVICE,
    INTERRUPT_GATE_ENABLED,
    INTERRUPT_GATE_MAX_LENGTH,
    INTERRUPT_GATE_MODEL_DIR,
    INTERRUPT_GATE_THRESHOLD,
    STT_HTTP_URL,
    VOICE_UPLOAD_DIR,
    HealthStatus,
    build_voice_catalog,
    make_error,
    resolve_kokoro_config_paths,
)
from session import RealtimeVoiceSession, SessionResources

SERVER_ID = os.environ.get("EXPERIMENT4_SERVER_ID", "experiment-4-server")
APP_START = time.monotonic()


def build_kokoro() -> Any | None:
    model_path, voices_path = resolve_kokoro_config_paths()
    try:
        resolved_model, resolved_voices = resolve_kokoro_paths(
            str(model_path),
            str(voices_path),
        )
        return load_kokoro(resolved_model, resolved_voices)
    except Exception:
        return None


KOKORO = build_kokoro()


def build_cerebras_client() -> Any:
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key or not api_key.strip():
        return None
    try:
        from cerebras.cloud.sdk import AsyncCerebras
    except ImportError:
        return None
    return AsyncCerebras(api_key=api_key.strip())


CEREBRAS_CLIENT = build_cerebras_client()


def build_interrupt_gate() -> InterruptGate | None:
    if not INTERRUPT_GATE_ENABLED:
        return None
    if not INTERRUPT_GATE_MODEL_DIR.exists():
        return None
    try:
        return InterruptGate(
            model_dir=INTERRUPT_GATE_MODEL_DIR,
            threshold=INTERRUPT_GATE_THRESHOLD,
            max_length=INTERRUPT_GATE_MAX_LENGTH,
            requested_device=INTERRUPT_GATE_DEVICE,
        )
    except Exception:
        return None


INTERRUPT_GATE = build_interrupt_gate()

app = FastAPI(title="Experiment 4 Voice Server", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def check_health() -> HealthStatus:
    model_path, voices_path = resolve_kokoro_config_paths()
    tts_up = model_path.exists() and voices_path.exists() and KOKORO is not None
    api_key = os.environ.get("CEREBRAS_API_KEY", "").strip()
    async with httpx.AsyncClient(timeout=2.0) as client:
        try:
            stt_res = await client.get(STT_HTTP_URL)
            stt_up = stt_res.status_code == 200
        except Exception:
            stt_up = False
        if CEREBRAS_CLIENT is not None and api_key:
            try:
                llm_res = await client.get(
                    f"{CEREBRAS_API_BASE_URL.rstrip('/')}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                llm_up = llm_res.status_code == 200
            except Exception:
                llm_up = False
        else:
            llm_up = False
    return HealthStatus(tts_up=tts_up, stt_up=stt_up, llm_up=llm_up)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Experiment 4 voice server is running."}


@app.get("/v1/health")
async def v1_health() -> dict[str, Any]:
    payload = (await check_health()).to_dict()
    payload["server_id"] = SERVER_ID
    payload["uptime_seconds"] = time.monotonic() - APP_START
    payload["model"] = DEFAULT_MODEL
    payload["poll_interval_ms"] = DEFAULT_POLL_INTERVAL_MS
    payload["interrupt_gate_enabled"] = INTERRUPT_GATE_ENABLED
    payload["interrupt_gate_up"] = INTERRUPT_GATE is not None
    payload["interrupt_gate_model_dir"] = str(INTERRUPT_GATE_MODEL_DIR)
    return payload


@app.get("/v1/voices")
async def v1_voices() -> list[dict[str, Any]]:
    return build_voice_catalog()


@app.post("/v1/voices")
async def upload_voice(file: UploadFile = File(...)) -> dict[str, str]:
    suffix = Path(file.filename or "voice.wav").suffix or ".wav"
    name = f"custom_{uuid.uuid4().hex[:12]}{suffix}"
    target = VOICE_UPLOAD_DIR / name
    target.write_bytes(await file.read())
    return {"name": name}


@app.websocket("/v1/realtime")
async def realtime_route(websocket: WebSocket) -> None:
    await websocket.accept(subprotocol="realtime")
    if KOKORO is None:
        await websocket.send_text(
            json.dumps(
                make_error(
                    "Kokoro TTS is not configured. Set EXPERIMENT4_KOKORO_MODEL_PATH and EXPERIMENT4_KOKORO_VOICES_PATH, or populate ~/.cache/kokoro-onnx."
                )
            )
        )
        await websocket.close(code=1011)
        return
    if CEREBRAS_CLIENT is None:
        await websocket.send_text(
            json.dumps(
                make_error(
                    "Cerebras is not configured. Set CEREBRAS_API_KEY and install experiment 4 requirements."
                )
            )
        )
        await websocket.close(code=1011)
        return
    session = RealtimeVoiceSession(
        websocket,
        SessionResources(
            server_id=SERVER_ID,
            cerebras_client=CEREBRAS_CLIENT,
            kokoro=KOKORO,
            interrupt_gate=INTERRUPT_GATE,
            model=DEFAULT_MODEL,
            poll_interval_ms=DEFAULT_POLL_INTERVAL_MS,
        ),
    )
    try:
        await session.start()
        while True:
            raw = await websocket.receive_text()
            await session.handle_client_event(raw)
    except WebSocketDisconnect:
        return
    finally:
        await session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.environ.get("EXPERIMENT4_HOST", "127.0.0.1"),
        port=int(os.environ.get("EXPERIMENT4_PORT", "8000")),
        reload=False,
    )
