"""Exercise file staging, validation, family eviction and output ownership via the studio job API."""
from karspark.api_common import workflows
from test_content import talk_files
from test_service import _state, env  # noqa: F401


async def test_studio_submission_and_result(env):
    headers = env.owner
    files = await talk_files(env)
    payload = {"type": "studio_video", "video": files["clip.mp4"], "background": files["key.png"]}
    for change in ({"background": None}, {"video": None}, {"video": files["key.png"]},
                   {"grade": "neon"}, {"model": "ltx-2.5"}, {"mask": files["key.png"]},
                   {"lighting_match": "on"}, {"background_scale": 0.9}, {"background_scale": 2.01},
                   {"background_scale": True}, {"background_scale": "1.5"}):
        r = await env.c.post("/v1/jobs", json={**payload, **change}, headers=headers)
        assert r.status_code == 400, r.text

    other = await env.key("other-studio-project", "standard")
    assert (await env.c.post("/v1/jobs", json=payload, headers=other)).status_code == 404
    # A large cached model must leave the Comfy process before the one-shot studio worker loads.
    engine = env.k.engines.engines["comfyui:comfy"]
    engine.loaded_model = "flux2"
    frees = env.comfy.frees
    env.clock.advance(121)
    options = {"grade": "warm", "lighting_match": "off", "background_scale": 1.15}
    r = await env.c.post("/v1/jobs", json={**payload, **options}, headers=headers)
    assert r.status_code == 201, r.text
    job = r.json()
    done = await env.until(lambda: _state(env, job["id"], "succeeded"))
    assert env.comfy.frees == frees + 1 and engine.loaded_model == ""
    sent = env.comfy.jobs[job["id"]]["body"]
    assert sent["params"] == {"model": "rvm-mobilenetv3", **options}
    assert sent["inputs"] == {"video": "video.mp4", "background": "background.png"}
    output, = done["outputs"]
    assert output["name"] == "studio.mp4" and output["mime"] == "video/mp4"
    assert (await env.c.get(output["url"], headers=headers)).content[4:8] == b"ftyp"
    assert (await env.c.get(output["url"], headers=other)).status_code == 404
    model = next(m for m in env.k.svc.models() if m["id"] == "rvm-mobilenetv3")
    assert model["capability"] == model["default_for"] == ["studio_video"]


def test_studio_spec_stages_paths_and_grade():
    ctx = {"job_dir": "/jobs/job1", "run_id": "attempt1", "out": "job1/out"}
    inputs = {"video": "job1/in/video.mp4", "background": "job1/in/background.png"}
    assert workflows().build("studio_video", {}, inputs, ctx) == {
        **ctx, "video": "/jobs/job1/in/video.mp4", "background": "/jobs/job1/in/background.png",
        "model": "rvm-mobilenetv3", "grade": "neutral", "lighting_match": "auto", "background_scale": 1.0}
