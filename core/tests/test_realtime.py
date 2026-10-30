import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect

from karspark import config as cfgmod

REPO = Path(__file__).resolve().parents[2]


def test_coldcall_mode_and_tier_validate():
    cfg = cfgmod.load(REPO)
    assert "coldcall" in cfg.modes
    assert cfg.modes["coldcall"].engines == ("voice:voice",)
    recipe = cfg.recipes["voice:voice"]
    assert recipe.kind == "media"
    assert "asr" in recipe.capabilities
    tier = cfg.tiers["coldcall"]
    assert tier.mode_change == "immediate"
    assert tier.preempt is True
    total = sum(cfg.recipes[r].memory_gib for r in cfg.modes["coldcall"].engines)
    assert total <= 115


def test_realtime_module_imports():
    from karspark.api_realtime import voice_ready

    assert callable(voice_ready)


# ---------------------------------------------------------------- route behaviour on a stub core (no engines)
class _Log:
    def __init__(self):
        self.requests, self.events = [], []

    def request(self, row, req_body=None, resp_body=None):
        self.requests.append(row)

    def scheduler_event(self, kind, **data):
        self.events.append((kind, data))


def _stub(ready=True, wait=0.0):
    recipe = SimpleNamespace(id="voice:voice", models=("parakeet-tdt-0.6b-v2", "kokoro"), port=1,
                             base_url="http://127.0.0.1:1")
    principal = SimpleNamespace(key_id="k1", name="caller", tier=SimpleNamespace(name="coldcall"))

    async def verify(key):
        return principal if key == "good" else None

    return SimpleNamespace(
        keys=SimpleNamespace(verify=verify),
        ratelimit=SimpleNamespace(check_request=lambda p: wait),
        log=_Log(),
        sched=SimpleNamespace(realtime=0, state=SimpleNamespace(current="coldcall")),
        cfg=SimpleNamespace(modes={"coldcall": SimpleNamespace(engines=("voice:voice",))},
                            recipes={"voice:voice": recipe}),
        engines=SimpleNamespace(ready=lambda rid: ready),
    )


def _app(k):
    from karspark.api_realtime import router

    app = FastAPI()
    app.state.k = k
    app.include_router(router)
    return app


def _close_code(app, headers):
    with TestClient(app) as c:
        with c.websocket_connect("/v1/asr/stream", headers=headers) as ws:
            try:
                ws.receive_text()
            except WebSocketDisconnect as e:
                return e.code
    return None


def test_asr_ws_bad_key_closes_4401_and_logs():
    k = _stub()
    assert _close_code(_app(k), {"Authorization": "Bearer nope"}) == 4401
    assert k.log.requests[-1]["status"] == 401 and k.log.requests[-1]["method"] == "WS"
    assert k.sched.realtime == 0


def test_asr_ws_rate_limited_closes_4429_and_logs_event():
    k = _stub(wait=12.0)
    assert _close_code(_app(k), {"Authorization": "Bearer good"}) == 4429
    assert k.log.events[-1][0] == "rate_limited"
    row = k.log.requests[-1]
    assert row["status"] == 429 and row["project"] == "caller" and row["tier"] == "coldcall"
    assert k.sched.realtime == 0


def test_asr_ws_voice_not_loaded_closes_4503():
    k = _stub(ready=False)
    assert _close_code(_app(k), {"Authorization": "Bearer good"}) == 4503
    assert k.log.requests[-1]["status"] == 503
    assert k.sched.realtime == 0


def test_tts_counter_only_counts_once_the_stream_starts():
    from karspark.api_realtime import tts_stream

    k = _stub()
    body = json.dumps({"text": "hello"}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def run():
        req = Request({"type": "http", "method": "POST", "path": "/v1/tts/stream", "headers": [],
                       "app": SimpleNamespace(state=SimpleNamespace(k=k))}, receive)
        resp = await tts_stream(req, p=None)
        # A client that drops before the first chunk never starts the generator: nothing to leak.
        assert k.sched.realtime == 0
        await resp.body_iterator.aclose()
        assert k.sched.realtime == 0

    asyncio.run(run())
