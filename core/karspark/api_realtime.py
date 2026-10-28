"""Realtime voice for cold calls: ASR stream + TTS stream through core.

The voice engine (recipes/voice) stays on loopback; these routes are the
only way in, with the caller's normal API key. Realtime needs the coldcall
mode loaded: callers first POST /v1/mode {"mode":"coldcall"} (the coldcall
tier switches at once), then open these. A live session holds the mode.
"""
from __future__ import annotations

import asyncio

import httpx
import websockets
from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from .api_common import bearer, err, principal

router = APIRouter()
VOICE_MODELS = ("parakeet-tdt-0.6b-v2", "kokoro")


def _voice_recipe(k):
    for rid in k.cfg.modes.get("coldcall", _NoMode()).engines:
        recipe = k.cfg.recipes.get(rid)
        if recipe and any(m in recipe.models for m in VOICE_MODELS):
            return recipe
    return None


class _NoMode:
    engines: tuple = ()


def voice_ready(k) -> bool:
    recipe = _voice_recipe(k)
    return bool(recipe and k.engines.ready(recipe.id))


@router.post("/v1/tts/stream")
async def tts_stream(request: Request, p=Depends(principal)):
    k = request.app.state.k
    if not voice_ready(k):
        return err(503, "voice is not loaded; request mode coldcall first", "service_unavailable")
    try:
        body = await request.json()
    except ValueError:
        return err(400, "body must be JSON")
    text = (body.get("text") or "").strip()
    if not text:
        return err(400, "text is required")
    recipe = _voice_recipe(k)
    k.sched.realtime += 1

    async def gen():
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=300)) as client:
                async with client.stream(
                    "POST", f"{recipe.base_url}/tts/stream",
                    json={"text": text, "voice": body.get("voice") or "us-female"},
                ) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        finally:
            k.sched.realtime -= 1

    return StreamingResponse(gen(), media_type="audio/wav")


@router.websocket("/v1/asr/stream")
async def asr_stream(ws: WebSocket) -> None:
    k = ws.app.state.k
    principal_obj = await k.keys.verify(bearer(ws.headers))
    if not principal_obj:
        await ws.close(code=4401)
        return
    if not voice_ready(k):
        await ws.close(code=4503)
        return
    recipe = _voice_recipe(k)
    await ws.accept()
    k.sched.realtime += 1
    try:
        async with websockets.connect(f"ws://127.0.0.1:{recipe.port}/asr/stream") as upstream:

            async def client_to_engine() -> None:
                while True:
                    msg = await ws.receive()
                    if msg.get("bytes"):
                        await upstream.send(msg["bytes"])
                    elif msg.get("text"):
                        await upstream.send(msg["text"])

            async def engine_to_client() -> None:
                async for text in upstream:
                    await ws.send_text(text if isinstance(text, str) else text.decode())

            done, pending = await asyncio.wait(
                [asyncio.create_task(client_to_engine()), asyncio.create_task(engine_to_client())],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"asr proxy failed: {type(exc).__name__}: {exc}", flush=True)
        try:
            await ws.close(code=4502)
        except Exception:
            pass
    finally:
        k.sched.realtime -= 1
