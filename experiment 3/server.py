from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import ollama
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from audio_pipeline import load_kokoro, resolve_kokoro_paths
from models import (
    OLLAMA_HTTP_URL,
    STT_HTTP_URL,
    VOICE_UPLOAD_DIR,
    HealthStatus,
    build_voice_catalog,
)
from session import RealtimeVoiceSession, SessionResources

SERVER_ID = os.environ.get("EXPERIMENT3_SERVER_ID", "experiment-3-server")
APP_START = time.monotonic()

KOKORO = load_kokoro(*resolve_kokoro_paths())
OLLAMA_CLIENT = ollama.AsyncClient(host=OLLAMA_HTTP_URL)

app = FastAPI(title="Experiment 3 Voice Server", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def check_health() -> HealthStatus:
    model_path, voices_path = resolve_kokoro_paths()
    tts_up = model_path.exists() and voices_path.exists()
    async with httpx.AsyncClient(timeout=2.0) as client:
        try:
            stt_res = await client.get(STT_HTTP_URL)
            stt_up = stt_res.status_code == 200
        except Exception:
            stt_up = False
        try:
            llm_res = await client.get(f"{OLLAMA_HTTP_URL}/api/tags")
            llm_up = llm_res.status_code == 200
        except Exception:
            llm_up = False
    return HealthStatus(tts_up=tts_up, stt_up=stt_up, llm_up=llm_up)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Experiment 3 voice server is running."}


@app.get("/v1/health")
async def v1_health() -> dict[str, Any]:
    payload = (await check_health()).to_dict()
    payload["server_id"] = SERVER_ID
    payload["uptime_seconds"] = time.monotonic() - APP_START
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
    session = RealtimeVoiceSession(
        websocket,
        SessionResources(
            server_id=SERVER_ID,
            ollama_client=OLLAMA_CLIENT,
            kokoro=KOKORO,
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
        host=os.environ.get("EXPERIMENT3_HOST", "127.0.0.1"),
        port=int(os.environ.get("EXPERIMENT3_PORT", "8000")),
        reload=False,
    )
