from karspark import workers
from test_service import _state, env  # noqa: F401


async def test_music_job_and_artifacts(env):
    project = await env.key("music-test", "standard")
    other = await env.key("other-project", "standard")
    engine = env.k.engines.engines["comfyui:comfy"]
    engine.loaded_model = "flux2"
    frees = env.comfy.frees
    env.clock.advance(121)

    body = {"type": "music", "prompt": "Low strings supporting a quiet voice", "bpm": None, "keyscale": None}
    reply = await env.c.post("/v1/jobs", json=body, headers=project)
    assert reply.status_code == 201, reply.text
    jid = reply.json()["id"]
    done = await env.until(lambda: _state(env, jid, "succeeded"))
    assert env.comfy.jobs[jid]["body"]["params"] == {
        "model": "acestep-v15-xl-base", "prompt": body["prompt"], "duration": 25, "seed": 0}
    assert engine.loaded_model == "" and env.comfy.frees == frees + 1
    outputs = {o["name"]: o for o in done["outputs"]}
    assert set(outputs) == {"music.wav", "receipt.json"}
    wav = await env.c.get(outputs["music.wav"]["url"], headers=project)
    assert wav.content[:4] == b"RIFF" and wav.content[8:12] == b"WAVE"
    assert (await env.c.get(outputs["receipt.json"]["url"], headers=other)).status_code == 404
    model = next(m for m in env.k.svc.models() if m["id"] == "acestep-v15-xl-base")
    assert model["capability"] == model["default_for"] == ["music"]


async def test_music_rejects_invalid_composition_controls(env):
    for change in ({"prompt": " "}, {"duration": 9.99}, {"duration": 30.1}, {"seed": -1},
                   {"bpm": 72.1}, {"keyscale": "yesterday"}, {"model": "ltx-2.5"}):
        body = {"type": "music", "prompt": "Low strings", **change}
        reply = await env.c.post("/v1/jobs", json=body, headers=env.owner)
        assert reply.status_code == 400, (change, reply.text)


async def test_music_low_memory_skips_generation_after_eviction(env, monkeypatch):
    engine = env.k.engines.engines["comfyui:comfy"]
    engine.loaded_model = "flux2"
    env.clock.advance(121)
    monkeypatch.setattr(env.k.engines, "mem_free", lambda: 19.0)
    monkeypatch.setattr(workers, "MEMORY_WAIT_S", 0)
    reply = await env.c.post("/v1/jobs", json={"type": "music", "prompt": "slow sparse piano"}, headers=env.owner)
    assert reply.status_code == 201, reply.text
    jid = reply.json()["id"]
    done = await env.until(lambda: _state(env, jid, "failed"))
    assert jid not in env.comfy.jobs and engine.loaded_model == ""
    assert "20 GiB" in done["error"]["message"]
