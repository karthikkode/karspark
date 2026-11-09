from test_service import env  # noqa: F401


async def test_realtime_endpoints_and_coldcall_are_retired(env):
    assert "coldcall" not in env.k.cfg.modes and "coldcall" not in env.k.cfg.tiers
    paths = set(env.c._transport.app.openapi()["paths"])
    assert "/v1/asr/stream" not in paths and "/v1/tts/stream" not in paths
    assert (await env.c.post("/v1/mode", json={"mode": "coldcall"}, headers=env.owner)).status_code == 404
