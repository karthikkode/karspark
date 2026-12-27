"""End to end through the HTTP API with fake engines: modes, text proxy, jobs, pause/resume, preemption,
ownership, idempotency."""
import asyncio
import json

import httpx
import pytest

from karspark import workers
from karspark.app import Karspark, create_app
from conftest import REPO, Clock
from fakes import FakeComfy, FakeRunner, FakeText, transport

PEPPER = "x" * 40
OWNER = "sk-ks-owner-test-key-0000000000"


def planner_id():
    return "fish-drama-3:speech"


@pytest.fixture
async def env(tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "POLL_S", 0.01)
    monkeypatch.setenv("KARSPARK_API_KEY", OWNER)
    clock = Clock()
    runner = FakeRunner()
    e = type("E", (), {})()
    e.temp = None  # hottest thermal zone the scheduler sees (None = no sensor)
    from karspark import config
    cfg = config.load(REPO)
    flash, tiny = FakeText("flash"), FakeText("tiny")
    comfy = FakeComfy(tmp_path)
    fish = FakeComfy(tmp_path)
    text_recipe, = cfg.modes["text"].engines
    handlers = {text_recipe: flash, "qwen3-0.6b:vllm": tiny, "mistral-5-nano:alzeo": FakeText("nano"),
                "comfyui:comfy": comfy, "fish-drama-3:speech": fish}
    http = httpx.AsyncClient(transport=transport(cfg, handlers, runner))
    k = Karspark(REPO, tmp_path, PEPPER, runner=runner, http=http, clock=clock, adopt=True, background=False,
                 tick_s=0.01, mem_free=lambda: 1000, poll_s=0.01, thermal=lambda: e.temp)
    app = create_app(k, with_mcp=False)
    await k.start()
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=10)
    e.k, e.c, e.clock, e.runner, e.comfy, e.flash, e.planner, e.fish = k, client, clock, runner, comfy, flash, flash, fish
    e.owner = {"Authorization": f"Bearer {OWNER}"}

    async def key(name, tier):
        r = await client.post("/admin/keys", json={"name": name, "tier": tier}, headers=e.owner)
        return {"Authorization": f"Bearer {r.json()['key']}"}

    e.key = key

    async def until(cond, timeout=5):
        for _ in range(int(timeout / 0.01)):
            v = cond()
            if asyncio.iscoroutine(v):
                v = await v
            if v:
                return v
            await asyncio.sleep(0.01)
        raise AssertionError("condition not met")

    e.until = until
    await until(lambda: k.sched.state.current == "kardata" and not k.sched.switching)
    assert runner.up == {"mistral-5-nano:alzeo"}
    await go_content(e)
    yield e
    await client.aclose()
    await k.stop()


async def go_text(env):
    r = await env.c.post("/v1/mode", json={"mode": "text"}, headers=env.owner)
    assert r.status_code in (200, 202)
    await env.until(lambda: env.k.sched.state.current == "text" and not env.k.sched.switching)


async def go_content(env):
    r = await env.c.post("/v1/mode", json={"mode": "content"}, headers=env.owner)
    assert r.status_code in (200, 202)
    await env.until(lambda: env.k.sched.state.current == "content" and not env.k.sched.switching)


async def test_content_proxies_authorised_text(env):
    assert env.k.sched.state.current == "content"
    assert env.runner.up == {"comfyui:comfy", "fish-drama-3:speech"}
    await go_text(env)
    r = await env.c.post("/v1/chat/completions", json={"model": "text", "messages": [{"role": "user", "content": "hi"}]}, headers=env.owner)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].startswith("flash:")
    assert "max_tokens" not in env.flash.requests[-1]
    r = await env.c.post("/v1/chat/completions", json={"model": "text", "stream": True, "messages": []}, headers=env.owner)
    assert "w4" in r.text and "[DONE]" in r.text
    await env.k.log.flush()
    rows = await env.k.log.requests(path="/v1/chat/completions")
    assert rows[0]["project"] == "karthik-coding" and rows[0]["tokens_out"] == 5


async def test_nano_uses_owner_selected_mode_and_queues_at_thirty_two_slots(env):
    model = "mistral-5-nano"
    chat = {"model": model, "reasoning_effort": "max", "messages": [{"role": "user", "content": "hi"}]}
    std = await env.key("research-project", "standard")
    assert (await env.c.post("/v1/mode", json={"mode": "kardata"}, headers=std)).status_code == 403
    assert (await env.c.post("/v1/chat/completions", json=chat, headers=env.owner)).status_code == 409

    response = await env.c.post("/v1/mode", json={"mode": "kardata"}, headers=env.owner)
    assert response.status_code in (200, 202)
    sched = env.k.sched
    await env.until(lambda: sched.state.current == "kardata" and not sched.switching)
    assert env.runner.up == {"mistral-5-nano:alzeo"}
    assert (await env.c.post("/v1/mode", json={"mode": "content"}, headers=std)).status_code == 403
    assert (await env.c.post("/v1/chat/completions", json=chat, headers=std)).status_code == 403
    result = await env.c.post("/v1/chat/completions", json=chat, headers=env.owner)
    assert result.status_code == 200 and result.json()["choices"][0]["message"]["content"].startswith("nano:")

    deepseek = (await env.c.post("/v1/jobs", json={"type": "text", "prompt": "wait for DeepSeek"},
                                headers=env.owner)).json()
    env.clock.advance(3601)
    await sched.tick()
    assert sched.state.current == "kardata" and not sched.switching
    queue = await sched.queue_view()
    assert any(row["job_id"] == deepseek["id"] and row["required_mode"] == "text" for row in queue)

    submitted = (await env.c.post("/v1/jobs", json={"type": "text", "model": model, "prompt": "research"},
                                  headers=env.owner)).json()
    await sched.tick()
    completed = await env.c.get(f"/v1/jobs/{submitted['id']}/wait?timeout=5", headers=env.owner)
    assert completed.json()["state"] == "succeeded"

    principal = await env.k.keys.verify(OWNER)
    tasks = [asyncio.create_task(sched.acquire_text(principal, model, 1, f"nano-{i}")) for i in range(33)]
    try:
        await env.until(lambda: len(sched.text_waiters) == 1 and sum(task.done() for task in tasks) == 32)
        stream = next(task.result()[1] for task in tasks if task.done())
        sched.release_text(stream)
        await env.until(lambda: all(task.done() for task in tasks))
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(result, tuple):
                sched.release_text(result[1])
    await go_text(env)
    await env.until(lambda: _state(env, deepseek["id"], "succeeded"))


async def test_auth_and_text_alias_reserved_on_all_paths(env):
    assert (await env.c.get("/v1/status")).status_code == 401
    std = await env.key("proj-a", "standard")
    for model in ("text", "deepseek-v4.1-flash"):
        for route, body in (("/v1/chat/completions", {"model": model, "messages": []}),
                            ("/v1/jobs", {"type": "text", "model": model, "prompt": "x"})):
            assert (await env.c.post(route, json=body, headers=std)).status_code == 403


async def test_media_waits_for_text_hold_then_runs(env):
    await go_text(env)
    std = await env.key("proj-a", "standard")
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "a cat"}, headers=std)).json()
    assert job["state"] == "queued" and job["waiting_for"]["code"] == "mode"
    env.clock.advance(1801)
    done = (await env.c.get(f"/v1/jobs/{job['id']}/wait?timeout=5", headers=std)).json()
    assert done["state"] == "succeeded" and env.k.sched.state.current == "content"
    assert (await env.c.get(done["outputs"][0]["url"], headers=std)).content.startswith(b"\x89PNG")


async def test_pause_resume_keeps_progress(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.comfy.steps = 400
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "a cat"}, headers=std)).json()
    await env.until(lambda: env.comfy.jobs.get(job["id"], {}).get("step", 0) >= 3)
    r = await env.c.post(f"/v1/jobs/{job['id']}/pause", headers=std)
    assert r.json()["state"] in ("pausing", "paused")
    await env.until(lambda: env.k.jobs.get(job["id"]), 1)
    j = await env.until(lambda: _state(env, job["id"], "paused"))
    step_at_pause = env.comfy.jobs[job["id"]]["step"]
    other = await env.key("proj-b", "standard")
    assert (await env.c.post(f"/v1/jobs/{job['id']}/resume", headers=other)).status_code == 404
    env.comfy.steps = step_at_pause + 3
    await env.c.post(f"/v1/jobs/{job['id']}/resume", headers=std)
    await env.until(lambda: _state(env, job["id"], "succeeded"))
    assert env.comfy.runs == [(job["id"], 0), (job["id"], step_at_pause)]  # continued, not restarted


async def _state(env, jid, want):
    j = await env.k.jobs.get(jid)
    return j if j["state"] == want else None


async def test_preemption_pauses_batch_for_critical(env):
    await go_content(env)
    batch, crit = await env.key("bulk", "batch"), await env.key("important", "critical")
    env.comfy.steps = 50
    b = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "bulk"}, headers=batch)).json()
    await env.until(lambda: env.comfy.jobs.get(b["id"], {}).get("step", 0) >= 2)
    c = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "now"}, headers=crit)).json()
    await env.until(lambda: _state(env, c["id"], "succeeded"), 10)
    bj = await env.until(lambda: _state(env, b["id"], "succeeded"), 10)
    assert bj["preemptions"] == 1
    order = [r[0] for r in env.comfy.runs]
    assert order == [b["id"], c["id"], b["id"]]
    ev = (await env.c.get(f"/v1/jobs/{b['id']}/events", headers=batch)).json()["data"]
    assert any("preempted by" in (e["reason"] or "") for e in ev)


async def test_coding_request_pauses_media_and_switches(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.comfy.steps = 10**6
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "long"}, headers=std)).json()
    await env.until(lambda: env.comfy.jobs.get(job["id"], {}).get("step", 0) >= 2)
    task = asyncio.create_task(env.c.post("/v1/chat/completions", json={"model": "deepseek-v4.1-flash", "messages": []}, headers=env.owner))
    await env.until(lambda: env.k.sched.state.text_requested_at is not None)
    env.clock.advance(299)
    await env.k.sched.tick()
    assert env.k.sched.state.current == "content" and not task.done()
    env.clock.advance(1)
    await env.k.sched.tick()
    r = await task
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].startswith("flash:")
    assert env.k.sched.state.current == "text"
    j = await env.k.jobs.get(job["id"])
    assert j["state"] == "queued" and j["paused_by"] == "system" and j["preemptions"] == 0
    st = (await env.c.get("/v1/status", headers=std)).json()
    assert st["mode"]["hold"]["kind"] == "text" and st["running_jobs"] == []


async def test_standard_mode_request_is_deferred_during_hold(env):
    std = await env.key("proj-a", "standard")
    await go_text(env)
    r = await env.c.post("/v1/mode", json={"mode": "content"}, headers=std)
    assert r.status_code == 202 and r.json()["status"] == "pending" and r.json()["reason"] == "text hold"
    assert int(r.headers["retry-after"]) > 1700
    env.clock.advance(1801)
    await env.until(lambda: env.k.sched.state.current == "content" and not env.k.sched.switching)
    r = await env.c.post("/v1/mode", json={"mode": "text"}, headers=std)
    assert r.status_code == 403


async def test_concurrent_ticks_start_one_switch(env):
    # request_mode() ticks inline while the loop ticks too; both once passed the `switching` check and ran two
    # switches in parallel, starting every engine twice (seen on the box at cutover)
    await go_text(env)
    sched = env.k.sched
    async def content_switches():
        await env.k.log.flush()
        return sum(e["kind"] == "mode_switch_start" and e["data"]["dst"] == "content"
                   and e["data"]["src"] != "content" for e in await env.k.log.scheduler_events())

    prior = await content_switches()
    n = env.runner.starts.count(planner_id())
    owner = await env.k.keys.verify(OWNER)
    await asyncio.gather(*[sched.tick() for _ in range(3)], sched.request_mode(owner, "content"),
                         *[sched.tick() for _ in range(3)])
    await env.until(lambda: sched.state.current == "content" and not sched.switching)
    assert env.runner.starts.count(planner_id()) == n + 1
    assert await content_switches() == prior + 1


async def test_validation_idempotency_and_cancel(env):
    std = await env.key("proj-a", "standard")
    r = await env.c.post("/v1/jobs", json={"type": "video", "prompt": "x", "audio": "music"}, headers=std)
    assert r.status_code == 400 and "audio" in r.json()["error"]["message"]
    r = await env.c.post("/v1/jobs", json={"type": "image", "prompt": "x", "model": "ltx-2.5"}, headers=std)
    assert r.status_code == 400
    r = await env.c.post("/v1/jobs", json={"type": "upscale_image", "image": "https://evil/x.png"}, headers=std)
    assert r.status_code == 400 and "remote URLs" in r.json()["error"]["message"]
    h = {**std, "Idempotency-Key": "abc"}
    a = await env.c.post("/v1/jobs", json={"type": "image", "prompt": "x"}, headers=h)
    b = await env.c.post("/v1/jobs", json={"type": "image", "prompt": "x"}, headers=h)
    assert a.status_code == 201 and b.status_code == 200 and a.json()["id"] == b.json()["id"]
    r = await env.c.post(f"/v1/jobs/{a.json()['id']}/cancel", headers=std)
    assert r.json()["state"] in ("cancelled", "cancelling")
    await env.until(lambda: _state(env, a.json()["id"], "cancelled"))
    r = await env.c.patch(f"/v1/jobs/{a.json()['id']}", json={"priority": 0}, headers=std)
    assert r.status_code == 409


async def test_upload_and_reference_images(env):
    std = await env.key("proj-a", "standard")
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 100
    r = await env.c.post("/v1/files", files={"file": ("char.png", png, "image/png")}, headers=std)
    assert r.status_code == 201, r.text
    fid = r.json()["file_id"]
    r = await env.c.post("/v1/jobs", json={"type": "image", "prompt": "her", "reference_images": [fid, r.json()["url"]],
                                           "priority": 0}, headers=std)
    assert r.status_code == 201, r.text
    j = await env.k.jobs.get(r.json()["id"])
    assert j["inputs"] == {"reference_images": ["reference_images_0.png", "reference_images_1.png"]}
    assert j["priority"] == 2 and j["priority_req"] == 0           # capped at the tier ceiling
    other = await env.key("proj-b", "standard")
    assert (await env.c.get(f"/v1/files/{fid}", headers=other)).status_code == 404


async def test_text_job_pause_continues_text(env):
    await go_text(env)
    env.planner.delay = 0.05
    env.planner.words = 40
    std = env.owner
    job = (await env.c.post("/v1/jobs", json={"type": "text", "prompt": "write a story"}, headers=std)).json()
    await env.until(lambda: _state(env, job["id"], "running"))
    await asyncio.sleep(0.3)
    await env.c.post(f"/v1/jobs/{job['id']}/pause", headers=std)
    j = await env.until(lambda: _state(env, job["id"], "paused"))
    partial = j["progress"]["partial"]
    assert partial.startswith("w0") and "w39" not in partial
    env.planner.delay = 0
    await env.c.post(f"/v1/jobs/{job['id']}/resume", headers=std)
    j = await env.until(lambda: _state(env, job["id"], "succeeded"))
    assert j["outputs"][0]["text"] == partial + "more "
    last = env.planner.requests[-1]
    assert last["continue_final_message"] and last["messages"][-1] == {"role": "assistant", "content": partial}


async def test_rate_limit_429(env):
    b = await env.key("bulk", "batch")   # 60 rpm
    codes = [(await env.c.get("/v1/mode", headers=b)).status_code for _ in range(62)]
    assert codes.count(429) >= 1 and codes[0] == 200


async def test_core_restart_adopts_engines_and_resumes_job(env, tmp_path):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.comfy.steps = 10**6
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "long"}, headers=std)).json()
    await env.until(lambda: env.comfy.jobs.get(job["id"], {}).get("step", 0) >= 2)
    starts = list(env.runner.starts)
    await env.k.stop()  # core dies; engines (detached) keep running, ComfyUI keeps sampling
    k2 = Karspark(REPO, tmp_path, PEPPER, runner=env.runner, http=httpx.AsyncClient(transport=env.k.http._transport),
                  clock=env.clock, background=False, tick_s=0.01, mem_free=lambda: 1000, poll_s=0.01)
    await k2.start()
    try:
        assert k2.sched.state.current == "content" and env.runner.starts == starts  # adopted, nothing restarted
        env.comfy.steps = env.comfy.jobs[job["id"]]["step"] + 3
        for _ in range(500):
            j = await k2.jobs.get(job["id"])
            if j["state"] == "succeeded":
                break
            await asyncio.sleep(0.01)
        assert j["state"] == "succeeded"
        assert [r for r in env.comfy.runs if r[0] == job["id"]] == [(job["id"], 0)]  # followed, not re-run
    finally:
        await k2.stop()
        env.k = k2


async def test_core_restart_reloads_only_engines_whose_recipe_changed(env, tmp_path):
    await go_content(env)
    env.runner.hashes[planner_id()] = "older-recipe"   # as if the planner's recipe was edited and deployed
    starts = list(env.runner.starts)
    await env.k.stop()
    k2 = Karspark(REPO, tmp_path, PEPPER, runner=env.runner, http=httpx.AsyncClient(transport=env.k.http._transport),
                  clock=env.clock, background=False, tick_s=0.01, mem_free=lambda: 1000, poll_s=0.01)
    await k2.start()
    try:
        for _ in range(500):
            if k2.engines.ready(planner_id()) and not k2.sched.switching:
                break
            await asyncio.sleep(0.01)
        assert env.runner.starts[len(starts):] == [planner_id()]   # ComfyUI adopted, the planner reloaded
        assert k2.engines.ready("comfyui:comfy") and k2.sched.state.current == "content"
    finally:
        await k2.stop()
        env.k = k2


async def test_cancel_the_engine_never_confirms_is_forced(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.comfy.steps = 10**6
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "stuck"}, headers=std)).json()
    await env.until(lambda: env.comfy.jobs.get(job["id"], {}).get("step", 0) >= 1)
    env.comfy.hold = True                                   # the engine stops answering the cancel
    await env.c.post(f"/v1/jobs/{job['id']}/cancel", headers=std)
    await asyncio.sleep(0.1)
    assert (await env.k.jobs.get(job["id"]))["state"] == "cancelling"
    env.clock.advance(121)
    await env.until(lambda: _is_state(env, job["id"], "cancelled"))
    nxt = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "next"}, headers=std)).json()
    env.comfy.hold, env.comfy.steps = False, 3
    await env.until(lambda: _is_state(env, nxt["id"], "succeeded"))   # the slot was freed


async def _is_state(env, job_id, state):
    return (await env.k.jobs.get(job_id))["state"] == state


async def test_cold_boot_starts_in_the_default_mode(env, tmp_path):
    await go_content(env)
    await env.k.stop()
    env.runner.up.clear()                                   # the box rebooted: no engine survived
    k2 = Karspark(REPO, tmp_path, PEPPER, runner=env.runner, http=httpx.AsyncClient(transport=env.k.http._transport),
                  clock=env.clock, background=False, tick_s=0.01, mem_free=lambda: 1000, poll_s=0.01)
    await k2.start()
    try:
        for _ in range(500):
            if not k2.sched.switching:
                break
            await asyncio.sleep(0.01)
        assert k2.sched.state.current == "kardata" and k2.engines.ready("mistral-5-nano:alzeo")
    finally:
        await k2.stop()
        env.k = k2


async def test_text_job_that_only_reasons_fails_clearly(env):
    # seen live: Qwen3.8-27B thinks by default and spent all 2000 max_tokens reasoning; the job "succeeded" empty
    await go_text(env)
    env.planner.think_only = True
    std = env.owner
    job = (await env.c.post("/v1/jobs", json={"type": "text", "prompt": "a story", "max_tokens": 50}, headers=std)).json()
    await env.until(lambda: _is_state(env, job["id"], "failed"))
    j = (await env.c.get(f"/v1/jobs/{job['id']}", headers=std)).json()
    assert "reasoning" in j["error"]["message"] and j["progress"]["reasoning_chars"] > 0


async def test_text_job_and_stream_stop_when_the_model_loops(env):
    await go_text(env)
    # with no max_tokens, a model stuck repeating itself would hold a slot until the context is full
    env.flash.loop = "I should check the map again. "
    job = (await env.c.post("/v1/jobs", json={"type": "text", "prompt": "a story"}, headers=env.owner)).json()
    await env.until(lambda: _is_state(env, job["id"], "failed"))
    j = (await env.c.get(f"/v1/jobs/{job['id']}", headers=env.owner)).json()
    assert "repeating itself" in j["error"]["message"] and "max_tokens" not in env.flash.requests[-1]
    r = await env.c.post("/v1/chat/completions", json={"model": "text", "stream": True,
                                                       "messages": [{"role": "user", "content": "hi"}]}, headers=env.owner)
    assert "repeating itself" in r.text and "[DONE]" not in r.text
    env.flash.loop = None
    r = await env.c.post("/v1/chat/completions", json={"model": "text", "stream": True,
                                                       "messages": [{"role": "user", "content": "hi"}]}, headers=env.owner)
    assert "[DONE]" in r.text     # the slot was released


async def test_speech_jobs_builtin_and_uploaded_voice(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    r = await env.c.post("/v1/jobs", json={"type": "speech", "text": "Once upon a time.", "voice": "narrator-male"},
                         headers=std)
    assert r.status_code == 201, r.text
    j = await env.k.jobs.get(r.json()["id"])
    assert j["model"] == "indextts-2.5" and j["params"]["voice"] == "narrator-male" and j["inputs"] == {}
    await env.until(lambda: _is_state(env, j["id"], "succeeded"))
    wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64
    fid = (await env.c.post("/v1/files", files={"file": ("me.wav", wav, "audio/wav")}, headers=std)).json()["file_id"]
    r = await env.c.post("/v1/jobs", json={"type": "speech", "text": "Hello.", "voice": fid}, headers=std)
    assert r.status_code == 201, r.text
    assert (await env.k.jobs.get(r.json()["id"]))["inputs"] == {"voice": "voice.wav"}
    png = (await env.c.post("/v1/files", files={"file": ("x.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64, "image/png")},
                            headers=std)).json()["file_id"]
    r = await env.c.post("/v1/jobs", json={"type": "speech", "text": "Hello.", "voice": png}, headers=std)
    assert r.status_code == 400 and "expected audio" in r.text
    r = await env.c.post("/v1/jobs", json={"type": "speech", "text": "  "}, headers=std)
    assert r.status_code == 400 and "text is required" in r.text


async def test_first_media_job_after_a_restart_frees_comfyui(env):
    # seen live: core restarted while ComfyUI held FLUX; it didn't know, skipped the free, and TTS hit OOM
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.k.engines.engines["comfyui:comfy"].loaded_model = None     # what a restarted core knows
    before = env.comfy.frees
    job = (await env.c.post("/v1/jobs", json={"type": "speech", "text": "Hello."}, headers=std)).json()
    await env.until(lambda: _is_state(env, job["id"], "succeeded"))
    assert env.comfy.frees == before + 1
    job = (await env.c.post("/v1/jobs", json={"type": "speech", "text": "Again."}, headers=std)).json()
    await env.until(lambda: _is_state(env, job["id"], "succeeded"))
    assert env.comfy.frees == before + 1                             # same family: no second free


async def test_thermal_hold_delays_media_until_cool(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.temp = 85.0  # hottest zone above thermal.start_below_c
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "hot"}, headers=std)).json()
    hold = await env.until(lambda: env.k.sched.thermal_hold)
    assert hold["hottest_c"] == 85.0
    st = (await env.c.get("/v1/status", headers=env.owner)).json()
    assert st["mode"]["thermal_hold"]["resume_below_c"] == 80.0
    assert (await env.c.get(f"/v1/jobs/{job['id']}", headers=std)).json()["state"] == "queued"
    assert not env.comfy.runs
    env.temp = 70.0
    await env.until(lambda: _state(env, job["id"], "succeeded"))
    assert env.k.sched.thermal_hold is None


async def test_thermal_pause_keeps_progress_and_resumes(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    env.comfy.steps = 50
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "long"}, headers=std)).json()
    await env.until(lambda: env.comfy.jobs.get(job["id"], {}).get("step", 0) >= 2)
    env.temp = 93.0  # at thermal.pause_c: pause at the next step, back in the queue
    j = await env.until(lambda: _state(env, job["id"], "queued"))
    assert j["paused_by"] == "system" and j["preemptions"] == 0
    await env.until(lambda: env.k.sched.thermal_hold)
    env.temp = 75.0
    await env.until(lambda: _state(env, job["id"], "succeeded"), 10)
    assert [r[0] for r in env.comfy.runs] == [job["id"], job["id"]]
    ev = (await env.c.get(f"/v1/jobs/{job['id']}/events", headers=std)).json()["data"]
    assert any("paused to cool" in (e["reason"] or "") for e in ev)


async def test_2_5d_jobs_validate_and_never_evict_the_image_model(env):
    await go_content(env)
    std = await env.key("proj-a", "standard")
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    fid = (await env.c.post("/v1/files", files={"file": ("kf.png", png, "image/png")}, headers=std)).json()["file_id"]
    job = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "a girl", "model": "flux3-klein"},
                            headers=std)).json()
    await env.until(lambda: _is_state(env, job["id"], "succeeded"))
    frees = env.comfy.frees
    for body in ({"type": "remove_background", "image": fid}, {"type": "depth", "image": fid, "resolution": 504},
                 {"type": "inpaint", "image": fid, "auto_mask": "foreground"},
                 {"type": "inpaint", "image": fid, "mask": fid, "grow": 8}):
        r = await env.c.post("/v1/jobs", json=body, headers=std)
        assert r.status_code == 201, r.text
        await env.until(lambda: _is_state(env, r.json()["id"], "succeeded"))
    assert env.comfy.frees == frees                     # small models stay loaded beside flux3-klein
    j = await env.k.jobs.get(r.json()["id"])
    assert j["model"] == "lama" and j["inputs"] == {"image": "image.png", "mask": "mask.png"}
    assert (await env.k.jobs.get(job["id"]))["model"] == "flux3-klein"
    for body, msg in (({"type": "inpaint", "image": fid}, "auto_mask"),
                      ({"type": "depth", "image": fid, "resolution": 500}, "multiple of 14"),
                      ({"type": "remove_background", "image": fid, "model": "lama"}, "can't do remove_background")):
        r = await env.c.post("/v1/jobs", json=body, headers=std)
        assert r.status_code == 400 and msg in r.text, r.text


async def test_text_job_sees_images_and_follows_a_json_schema(env):
    await go_text(env)
    std = env.owner
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    fid = (await env.c.post("/v1/files", files={"file": ("kf.png", png, "image/png")}, headers=std)).json()["file_id"]
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    r = await env.c.post("/v1/jobs", json={"type": "text", "prompt": "does it match?", "images": [fid],
                                           "json_schema": schema}, headers=std)
    assert r.status_code == 201, r.text
    await env.until(lambda: _is_state(env, r.json()["id"], "succeeded"))
    req = env.planner.requests[-1]
    assert req["response_format"]["json_schema"]["schema"] == schema and "json_schema" not in req
    parts = req["messages"][-1]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and parts[-1]["text"] == "does it match?"
    r = await env.c.post("/v1/jobs", json={"type": "text", "prompt": "x", "json_schema": "nope"}, headers=std)
    assert r.status_code == 400 and "json_schema" in r.text


async def test_cleanup_expires_finished_job_files_and_preserves_job_history(env):
    k = env.k
    owner = await k.keys.verify(OWNER)
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    standalone = await k.files.save(owner, "reference.png", png)
    expired_upload = await k.files.save(owner, "expired.png", png)
    await k.db.update("files", "id", expired_upload["id"], {"expires": env.clock()})
    old = k.jobs.prepare(owner, "image", "flux2-dev", {}, None, idem_key="old-job")
    recent = k.jobs.prepare(owner, "image", "flux2-dev", {}, None)
    paused = k.jobs.prepare(owner, "image", "flux2-dev", {}, None)
    await k.jobs.publish([old, recent, paused])
    path = k.jobs.dir(old["id"]) / "out" / "image.png"
    path.parent.mkdir()
    path.write_bytes(png)
    output = await k.files.register_output(owner, old["id"], path)
    await k.db.update("files", "id", output["id"], {"expires": env.clock() + 30 * 86400})
    await k.files.resolve_input(owner, output["id"], k.jobs.dir(paused["id"]) / "in", "reference")
    cutoff = env.clock() - 2 * 86400
    await k.jobs.set(old["id"], "succeeded", finished=cutoff, outputs=[{"file_id": output["id"]}])
    await k.jobs.set(recent["id"], "failed", created=cutoff - 1, finished=cutoff + 1)
    await k.jobs.set(paused["id"], "paused", created=cutoff - 1)

    meta = await env.c.get(f"/v1/files/{output['id']}", headers=env.owner)
    assert meta.json()["expires"] == env.clock()
    _, admin_key = await k.keys.create("admin-only", "standard", scopes=["admin"])
    denied = await env.c.post("/admin/cleanup", headers={"Authorization": f"Bearer {admin_key}"})
    assert denied.status_code == 403

    cleaned = await env.c.post("/admin/cleanup", headers=env.owner)
    assert cleaned.status_code == 200
    assert cleaned.json() == {"cutoff": cutoff, "jobs_expired": 1, "job_folders_removed": 1,
                              "output_files_expired": 1, "errors": 0}
    assert not k.jobs.dir(old["id"]).exists()
    assert (k.jobs.dir(paused["id"]) / "in" / "reference.png").read_bytes() == png
    assert k.jobs.dir(recent["id"]).is_dir()
    assert k.files.path(standalone).is_file()
    assert k.files.path(expired_upload).is_file()
    assert [upload["id"] for upload in await k.files.expired_uploads()] == [expired_upload["id"]]

    history = (await env.c.get(f"/v1/jobs/{old['id']}", headers=env.owner)).json()
    assert history["state"] == "succeeded" and history["artifacts_expired_at"] == env.clock()
    assert history["outputs"][0]["file_id"] == output["id"]
    assert (await k.jobs.by_idem(owner, "old-job"))["id"] == old["id"]
    assert (await env.c.get(f"/v1/files/{output['id']}/content", headers=env.owner)).status_code == 404
    assert (await k.artifact_cleanup.run())["jobs_expired"] == 0
    await k.log.flush()
    sweeps = [row for row in await k.log.scheduler_events() if row["kind"] == "artifact_cleanup"]
    assert [row["data"]["jobs_expired"] for row in sweeps] == [0, 1]
