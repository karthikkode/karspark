"""Realtime voice for cold calls: ASR stream + TTS stream through core.

The voice engine (recipes/voice) stays on loopback; these routes are the
only way in, with the caller's normal API key. Realtime needs the coldcall
mode loaded: callers first POST /v1/mode {"mode":"coldcall"} (the coldcall
tier switches at once), then open these. A live session holds the mode.
"""
from __future__ import annotations

import asyncio
import time

import httpx
import websockets
from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from .api_common import bearer, err, principal
from .auditlog import new_request_id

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


TTS_OPENAPI = {"requestBody": {"required": True, "content": {"application/json": {"schema": {
    "type": "object", "required": ["text"], "properties": {
        "text": {"type": "string"},
        "voice": {"type": "string", "enum": ["us-female", "us-male", "uk-female", "uk-male"], "default": "us-female"},
    }}}}}}
TTS_RESPONSES = {
    200: {"description": "A sequence of complete WAV files (24 kHz mono 16-bit), one per sentence; split on RIFF "
                         "headers.", "content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}}},
    503: {"description": "voice is not loaded; request mode coldcall first"},
}


@router.post("/v1/tts/stream", summary="Stream speech (coldcall mode)", response_class=StreamingResponse,
             responses=TTS_RESPONSES, openapi_extra=TTS_OPENAPI)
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

    async def gen():
        # Counted inside the generator so a client that drops before the first chunk never leaks it.
        k.sched.realtime += 1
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
    """Close codes: 4401 bad key, 4429 rate limited, 4503 voice not loaded, 4502 engine failed.

    The socket is accepted before any close so the client always sees the code. No HTTP middleware
    runs for websockets, so this logs its own `requests` row (method WS) and applies the key's rate limit.
    """
    k = ws.app.state.k
    t0 = time.perf_counter()
    client = ws.client or (None,)
    row = {"request_id": new_request_id(), "method": "WS", "path": ws.url.path, "ip": client[0],
           "status": 101, "stream": 1}
    sizes = {"in": 0, "out": 0}

    async def refuse(code, status, error):
        row.update(status=status, error=error)
        await ws.accept()
        await ws.close(code=code)

    p = await k.keys.verify(bearer(ws.headers))
    try:
        if not p:
            return await refuse(4401, 401, "missing or invalid API key")
        row.update(key_id=p.key_id, project=p.name, tier=p.tier.name)
        wait = k.ratelimit.check_request(p)
        if wait:
            k.log.scheduler_event("rate_limited", project=p.name, wait_s=round(wait, 1))
            return await refuse(4429, 429, f"rate limit for tier {p.tier.name}; retry in {wait:.0f}s")
        if not voice_ready(k):
            return await refuse(4503, 503, "voice is not loaded; request mode coldcall first")
        recipe = _voice_recipe(k)
        row["model"] = "parakeet-tdt-0.6b-v2"
        await ws.accept()
        k.sched.realtime += 1
        try:
            await _proxy(ws, recipe, sizes)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            print(f"asr proxy failed: {type(exc).__name__}: {exc}", flush=True)
            row.update(status=502, error=f"{type(exc).__name__}: {exc}"[:500])
            try:
                await ws.close(code=4502)
            except Exception:
                pass
        finally:
            k.sched.realtime -= 1
    finally:
        row.update(t=time.time(), total_ms=round((time.perf_counter() - t0) * 1000, 1), bytes_in=sizes["in"],
                   bytes_out=sizes["out"], mode=k.sched.state.current)
        k.log.request(row)


async def _proxy(ws: WebSocket, recipe, sizes) -> None:
    async with websockets.connect(f"ws://127.0.0.1:{recipe.port}/asr/stream") as upstream:

        async def client_to_engine() -> None:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(msg.get("code", 1000))
                if msg.get("bytes"):
                    sizes["in"] += len(msg["bytes"])
                    await upstream.send(msg["bytes"])
                elif msg.get("text"):
                    await upstream.send(msg["text"])

        async def engine_to_client() -> None:
            async for text in upstream:
                text = text if isinstance(text, str) else text.decode()
                sizes["out"] += len(text)
                await ws.send_text(text)

        tasks = [asyncio.create_task(client_to_engine()), asyncio.create_task(engine_to_client())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            task.result()  # re-raise a disconnect or an engine failure
