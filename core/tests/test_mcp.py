"""The karspark MCP server over real Streamable HTTP (in-process ASGI), with the same fake engines."""
import asyncio
import json

import httpx
import httpx2
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from karspark import workers
from karspark.app import Karspark, create_app
from conftest import REPO, Clock
from fakes import FakeComfy, FakeRunner, FakeText, transport

OWNER = "sk-ks-owner-test-key-0000000000"


@pytest.fixture
async def served(tmp_path, monkeypatch):
    monkeypatch.setattr(workers, "POLL_S", 0.01)
    monkeypatch.setenv("KARSPARK_API_KEY", OWNER)
    from karspark import config
    cfg = config.load(REPO)
    runner = FakeRunner()
    comfy = FakeComfy(tmp_path, steps=3)
    text_recipe, = cfg.modes["text"].engines
    handlers = {text_recipe: FakeText("flash"), "qwen3-0.6b:vllm": FakeText("tiny"),
                "mistral-5-nano:alzeo": FakeText("nano"),
                "comfyui:comfy": comfy, "fish-drama-3:speech": FakeComfy(tmp_path)}
    k = Karspark(REPO, tmp_path, "x" * 40, runner=runner, http=httpx.AsyncClient(transport=transport(cfg, handlers, runner)),
                 clock=Clock(), background=False, tick_s=0.01, mem_free=lambda: 1000, poll_s=0.01)
    app = create_app(k)
    started, stop = asyncio.Event(), asyncio.Event()

    async def life():  # anyio scopes must be entered and left in the same task
        async with app.router.lifespan_context(app):
            started.set()
            await stop.wait()

    t = asyncio.create_task(life())
    await started.wait()
    for _ in range(500):
        if not k.sched.switching:
            break
        await asyncio.sleep(0.01)
    assert k.sched.state.current == "kardata" and runner.up == {"mistral-5-nano:alzeo"}
    await k.sched.request_mode(await k.keys.verify(OWNER), "content")
    for _ in range(500):
        if k.sched.state.current == "content" and not k.sched.switching:
            break
        await asyncio.sleep(0.01)
    yield app, k
    stop.set()
    await t


def client(app, key):
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://karspark",
                              headers={"Authorization": f"Bearer {key}"}, timeout=30)


async def test_mcp_needs_a_key(served):
    app, _ = served
    async with client(app, "wrong") as c:
        r = await c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r.status_code == 401


async def test_tools_status_text_and_image(served):
    app, k = served
    async with client(app, OWNER) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        names = {t.name for t in (await s.list_tools()).tools}
        assert {"generate_text", "generate_image", "generate_speech", "split_layers", "upscale_image", "generate_video", "upscale_video",
                "get_job", "wait_job", "pause_job", "resume_job", "cancel_job", "set_priority", "status", "list_jobs",
                "queue", "job_events", "list_models", "usage", "recent_requests", "request_mode", "upload_file",
                "remove_background", "estimate_depth", "inpaint_image", "submit_batch", "transcribe_audio", "generate_talking_video",
                "check_speaker_similarity", "compose_studio_video", "generate_music"} <= names
        st = await s.call_tool("status", {})
        data = json.loads(st.content[0].text)
        assert data["mode"]["current"] == "content" and data["you"]["tier"] == "owner"
        await s.call_tool("request_mode", {"mode": "text"})
        for _ in range(500):
            if k.sched.state.current == "text" and not k.sched.switching:
                break
            await asyncio.sleep(0.01)
        t = await s.call_tool("generate_text", {"prompt": "hello"})
        assert json.loads(t.content[0].text)["text"].startswith("flash:")
        t = await s.call_tool("generate_text", {"prompt": "a long story", "as_job": True, "wait_s": 5})
        job = json.loads(t.content[0].text)
        assert job["kind"] == "text" and job["state"] == "succeeded" and job["outputs"][0]["text"].startswith("w0")
        await s.call_tool("request_mode", {"mode": "content"})
        for _ in range(500):
            if k.sched.state.current == "content" and not k.sched.switching:
                break
            await asyncio.sleep(0.01)
        img = await s.call_tool("generate_image", {"prompt": "a cat", "wait_s": 10})
        kinds = [c.type for c in img.content]
        assert kinds[0] == "image" and kinds[-1] == "text", img.content
        job = json.loads(img.content[-1].text)
        assert job["state"] == "succeeded" and job["params"]["steps"] if "steps" in job["params"] else True
        a = await s.call_tool("generate_image", {"prompt": "a dog", "idempotency_key": "dog-1", "wait_s": 0})
        b = await s.call_tool("generate_image", {"prompt": "a dog", "idempotency_key": "dog-1", "wait_s": 0})
        assert json.loads(a.content[-1].text)["id"] == json.loads(b.content[-1].text)["id"]
        bodies = [{"type": "image", "prompt": "batch-cat"}, {"type": "image", "prompt": "batch-dog"}]
        batch = json.loads((await s.call_tool("submit_batch", {"jobs": bodies, "idempotency_key": "mcp-batch"})).content[0].text)
        replay = json.loads((await s.call_tool("submit_batch", {"jobs": bodies, "idempotency_key": "mcp-batch"})).content[0].text)
        assert len(batch["data"]) == 2
        assert [j["id"] for j in batch["data"]] == [j["id"] for j in replay["data"]]
        for item in batch["data"]:
            await s.call_tool("wait_job", {"job_id": item["id"], "timeout_s": 5})
        import base64
        uploaded = json.loads((await s.call_tool("upload_file", {"name": "voice.wav", "data_base64": base64.b64encode(
            b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 64).decode()})).content[0].text)
        speech = await s.call_tool("generate_speech", {"model": "fish-drama-3", "text": "Hello", "voice": uploaded["file_id"],
                                                        "voice_text": "Reference", "wait_s": 5})
        fish = json.loads(speech.content[-1].text)
        assert fish["model"] == "fish-drama-3" and fish["params"]["lang"] == "EN"
        designed = json.loads((await s.call_tool("generate_speech", {
            "model": "fish-drama-3", "text": "Hello", "voice_description": "young woman, warm", "wait_s": 5})).content[-1].text)
        assert designed["model"] == "fish-drama-3" and designed["params"]["voice_description"] == "young woman, warm"
        assert "voice" not in designed["params"]
        default = json.loads((await s.call_tool("generate_speech", {"text": "Hello", "wait_s": 5})).content[-1].text)
        assert default["model"] == "indextts-2.5" and default["params"]["lang"] == "EN"
        assert default["params"]["pause_ms"] == 600
        ev = json.loads((await s.call_tool("job_events", {"job_id": job["id"]})).content[0].text)
        assert [e["state"] for e in ev["events"]][-1] == "succeeded"
        res = await s.read_resource("karspark://status")
        assert json.loads(res.contents[0].text)["mode"]["current"] == "content"
    await k.log.flush()
    tools = [r["tool"] for r in await k.log.requests(path="/mcp", limit=200)]
    assert "generate_image" in tools and "status" in tools


async def test_music_tool_submits_composition_controls(served):
    app, _ = served
    async with client(app, OWNER) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        requested = {"prompt": "Sparse piano under narration", "duration": 17.5,
                     "bpm": 72, "keyscale": "D minor", "seed": 5}
        reply = await s.call_tool("generate_music", {**requested, "wait_s": 0})
        assert not reply.is_error, reply.content[0].text
        assert json.loads(reply.content[0].text)["params"] == {**requested, "model": "acestep-v15-xl-base"}


async def test_studio_tool_submits_matching_and_scale(served):
    app, _ = served
    async with client(app, OWNER) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        ids = {}
        for name, data in (("camera.mp4", "AAAAGGZ0eXBtcDQyAAAAAAAA"), ("plate.png", "iVBORw0KGgoAAAAAAAAAAAAA")):
            upload = await s.call_tool("upload_file", {"name": name, "data_base64": data})
            ids[name] = json.loads(upload.content[0].text)["file_id"]
        args = {"video": ids["camera.mp4"], "background": ids["plate.png"], "wait_s": 0}
        requested = {"lighting_match": "off", "background_scale": 1.25}
        reply = await s.call_tool("compose_studio_video", {**args, **requested})
        assert not reply.is_error, reply.content[0].text
        params = json.loads(reply.content[0].text)["params"]
        assert params == {"model": "rvm-mobilenetv3", "grade": "neutral", **requested}


async def test_transcription_tool_returns_native_text_and_unreviewed_quality(served):
    app, _ = served
    async with client(app, OWNER) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        upload = await s.call_tool("upload_file", {"name": "speech.wav", "data_base64": "UklGRiQAAABXQVZFZm10IA=="})
        fid = json.loads(upload.content[0].text)["file_id"]
        jobs = []
        for language in ("en", "te"):
            reply = await s.call_tool("transcribe_audio", {"audio": fid, "language": language, "wait_s": 5,
                                                         "idempotency_key": "mcp-asr-" + language})
            assert not reply.is_error
            job = json.loads(reply.content[0].text)
            assert job["state"] == "succeeded" and job["kind"] == "transcription"
            transcript = job["transcription"]
            assert transcript["language"] == language
            assert transcript["text"] == ("Hello, world." if language == "en" else "హలో వరల్డ్.")
            assert transcript["quality"]["status"] == "unreviewed"
            jobs.append(job)
        assert jobs[0]["id"] != jobs[1]["id"]


async def test_speaker_similarity_tool_returns_compact_scores(served):
    app, _ = served
    async with client(app, OWNER) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        upload = await s.call_tool("upload_file", {"name": "ref.wav", "data_base64": "UklGRiQAAABXQVZFZm10IA=="})
        fid = json.loads(upload.content[0].text)["file_id"]
        reply = await s.call_tool("check_speaker_similarity", {"reference": fid, "takes": [fid, fid],
                                                              "labels": ["s11", "s37"], "wait_s": 5,
                                                              "idempotency_key": "mcp-spk"})
        assert not reply.is_error
        job = json.loads(reply.content[0].text)
        assert job["state"] == "succeeded" and job["kind"] == "speaker_similarity"
        rows = job["speaker_similarity"]["takes"]
        assert [r["label"] for r in rows] == ["s11", "s37"]
        assert set(rows[0]) == {"index", "label", "score", "min_segment_score", "min_segment_start_s"}


async def test_talking_video_tool_submits_keyframe_and_audio(served):
    app, _ = served
    async with client(app, OWNER) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        ids = []
        for name, data in (("line.wav", "UklGRiQAAABXQVZFZm10IA=="), ("key.png", "iVBORw0KGgoAAAAAAAAAAAAA")):
            up = await s.call_tool("upload_file", {"name": name, "data_base64": data})
            ids.append(json.loads(up.content[0].text)["file_id"])
        reply = await s.call_tool("generate_talking_video", {"prompt": "she laughs", "audio": ids[0], "image": ids[1],
                                                            "speaker": "the woman on the left", "wait_s": 0})
        assert not reply.is_error, reply.content[0].text
        job = json.loads(reply.content[0].text)
        assert job["kind"] == "talking_video" and job["model"] == "ltx-2.5"
        bad = await s.call_tool("generate_talking_video", {"prompt": "x", "audio": ids[0], "wait_s": 0})
        assert bad.is_error           # no keyframe or clip: rejected before anything is queued


def test_inline_previews_stay_small():
    # seen live: a 1024x1024 FLUX PNG inline was over 1 MB as base64 and broke the client's SSE limit
    import io, os
    from PIL import Image as PImage
    from karspark.mcp_server import INLINE_BUDGET, PREVIEW_PX, _preview
    buf = io.BytesIO()
    PImage.frombytes("RGB", (1600, 1600), os.urandom(1600 * 1600 * 3)).save(buf, "PNG")
    data, fmt = _preview(buf.getvalue(), "image/png")
    assert len(buf.getvalue()) > 4 * INLINE_BUDGET and fmt == "jpeg" and len(data) < INLINE_BUDGET
    assert max(PImage.open(io.BytesIO(data)).size) == PREVIEW_PX
    buf = io.BytesIO()
    PImage.new("RGBA", (1024, 1024), (255, 0, 0, 128)).save(buf, "PNG")
    assert _preview(buf.getvalue(), "image/png")[1] == "png"     # layers keep their alpha


async def test_mcp_rejects_voice_lora_for_non_owner_batch(served, caplog):
    app, k = served
    _, key = await k.keys.create("voice-project", "standard", scopes=["coding"])
    async with client(app, key) as http, streamable_http_client("http://karspark/mcp", http_client=http) as (rd, wr), \
            ClientSession(rd, wr) as s:
        await s.initialize()
        result = await s.call_tool("submit_batch", {"jobs": [{"type": "voice_lora"}]})
        assert result.is_error and "voice_lora requires an owner key" in caplog.text
        assert not await k.jobs.list()
