"""Private pilot admission, input paths, shared memory, thermal pause and output ownership."""
import pytest

from karspark import workers
from karspark.api_common import workflows
from test_service import _state, env  # noqa: F401


async def payload(env):
    async def upload(name, data):
        r = await env.c.post("/v1/files", files={"file": (name, data)}, headers=env.owner)
        return r.json()["file_id"]

    clips = [await upload(f"{i}.wav", b"RIFF\0\0\0\0WAVEfmt " + bytes([i])) for i in range(2)]
    return {"type": "voice_lora", "manifest": await upload("labels.json", b"{}"), "clips": clips, "seed": 0}


async def test_owner_required_including_batch_and_model_aliases(env):
    body = await payload(env)
    _, key = await env.k.keys.create("scoped-project", "standard", scopes=["admin", "coding"])
    project = {"Authorization": f"Bearer {key}"}
    assert (await env.c.post("/v1/jobs", json=body)).status_code == 401
    for route, request in (
        ("/v1/jobs", body), ("/v1/jobs", {"kind": "voice_lora"}),
        ("/v1/jobs", {"type": "speech", "model": "indicf5-lora"}),
        ("/v1/images/generations", {"prompt": "test", "model": "indicf5-lora"}),
        ("/v1/jobs/batch", {"jobs": [{"type": "image", "prompt": "test"}, body]}),
    ):
        assert (await env.c.post(route, json=request, headers=project)).status_code == 403
    assert not await env.k.jobs.list()
    assert not env.comfy.runs
    model = next(m for m in env.k.svc.models() if m["id"] == "indicf5-lora")
    assert model["owner_only"] and model["validation_only"]
    assert model["capability"] == model["default_for"] == ["voice_lora"]
    assert model["modes"] == ["content"]


async def test_only_registered_uploads_and_bounded_parameters(env):
    body = await payload(env)
    clip = body["clips"][0]
    for change in ({"seed": -1}, {"seed": True}, {"seed": 2**31}, {"rank": 64}, {"job_dir": "/tmp"},
                   {"clips": []}, {"clips": clip}, {"clips": [clip] * 5001}, {"clips": [body["manifest"]]},
                   {"clips": ["/jobs/other/in/clip.wav"]}, {"manifest": clip}, {"manifest": "e30="},
                   {"manifest": None}, {"manifest": "/v1/files/" + body["manifest"]}, {"model": "ltx-2.5"}):
        r = await env.c.post("/v1/jobs", json={**body, **change}, headers=env.owner)
        assert r.status_code == 400, r.text
    assert not await env.k.jobs.list()
    assert not list((env.k.jobs.data / "jobs").glob("job_*"))


def test_workflow_scopes_paths_and_preserves_order():
    wf = workflows()
    ctx = {"job_dir": "/jobs/job_01", "out": "job_01/out", "run_id": "attempt1"}
    inputs = {"clips": [f"job_01/in/clips_{i}.wav" for i in range(3093)], "manifest": "job_01/in/manifest.json"}
    params = {"seed": 2**31 - 1}
    spec = wf.build("voice_lora", params, inputs, ctx)
    assert spec == {**params, **ctx, "model": "indicf5-lora",
                    "manifest": "/jobs/job_01/in/manifest.json", "clips": ["/jobs/" + f for f in inputs["clips"]]}
    for change in ({"manifest": "job_02/in/manifest.json"}, {"clips": ["job_01/in/clips_0.wav/../../out"]},
                   {"clips": ["job_01/in/clips_1.wav"]}, {"extra": "job_01/in/manifest.json"}):
        with pytest.raises(wf.WorkflowError):
            wf.build("voice_lora", params, {**inputs, **change}, ctx)


async def test_training_stages_ordered_inputs_and_resumes_after_cooling(env):
    body = await payload(env)
    project = await env.key("other", "standard")
    engine = env.k.engines.engines["comfyui:comfy"]
    engine.loaded_model = "flux2"
    env.clock.advance(121)
    env.comfy.steps = 200
    r = await env.c.post("/v1/jobs", json=body, headers={**env.owner, "Idempotency-Key": "pilot"})
    assert r.status_code == 201, r.text
    jid = r.json()["id"]
    await env.until(lambda: env.comfy.jobs.get(jid, {}).get("step", 0) >= 2)
    assert env.comfy.frees == 1 and engine.loaded_model == "indicf5-lora"
    sent = env.comfy.jobs[jid]["body"]
    assert sent["inputs"] == {"clips": ["clips_0.wav", "clips_1.wav"], "manifest": "manifest.json"}
    assert sent["params"] == {"model": "indicf5-lora", "seed": 0}
    assert not any(fid in r.text for fid in [body["manifest"], *body["clips"]])
    other_status = (await env.c.get("/v1/status", headers=project)).json()["running_jobs"][0]
    assert other_status["progress"] is None and "id" not in other_status
    assert (await env.c.get(f"/v1/jobs/{jid}", headers=project)).status_code == 404
    assert (await env.c.get(f"/v1/files/{body['manifest']}/content", headers=project)).status_code == 404
    env.temp = 93
    await env.until(lambda: _state(env, jid, "queued"))
    assert engine.loaded_model == ""
    step = env.comfy.jobs[jid]["step"]
    env.comfy.steps = step + 2
    env.temp = 76
    done = await env.until(lambda: _state(env, jid, "succeeded"))
    assert env.comfy.runs == [(jid, 0), (jid, step)]
    assert engine.loaded_model == ""
    url = done["outputs"][0]["url"]
    assert (await env.c.get(url, headers=project)).status_code == 404
    assert (await env.c.get(url, headers=env.owner)).json() == sent["params"]


async def test_training_refuses_short_headroom_after_family_eviction(env, monkeypatch):
    engine = env.k.engines.engines["comfyui:comfy"]
    engine.loaded_model = "flux2"
    env.clock.advance(121)
    monkeypatch.setattr(env.k.engines, "mem_free", lambda: 49.9)
    monkeypatch.setattr(workers, "MEMORY_WAIT_S", 0)
    r = await env.c.post("/v1/jobs", json=await payload(env), headers=env.owner)
    failed = await env.until(lambda: _state(env, r.json()["id"], "failed"))
    assert not env.comfy.runs and engine.loaded_model == ""
    assert "50 GiB" in failed["error"]["message"]


async def test_training_rechecks_tier_before_gpu_admission(env):
    env.temp = 90
    kid, key = await env.k.keys.create("pilot-owner", "owner")
    r = await env.c.post("/v1/jobs", json=await payload(env), headers={"Authorization": "Bearer " + key})
    assert r.status_code == 201
    await env.k.keys.set_tier(kid, "standard")
    env.temp = 75
    failed = await env.until(lambda: _state(env, r.json()["id"], "failed"))
    assert "active owner" in failed["error"]["message"]
    assert not env.comfy.runs


@pytest.mark.parametrize("name", ["indic-speak-lora", "svara-tts-v1-lora"])
async def test_discrete_adapter_access(env, name):
    body = dict(await payload(env), model=name)
    std = await env.key("other", "standard")
    assert (await env.c.post("/v1/jobs", json=body, headers=std)).status_code == 403
    env.temp = 93
    assert (await env.c.post("/v1/jobs", json=body, headers=env.owner)).status_code == 201
    model = next(m for m in env.k.svc.models() if m["id"] == name)
    assert model["owner_only"] and model["capability"] == ["voice_lora"]
