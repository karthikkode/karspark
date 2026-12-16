"""The Python SDK (clients/python) against the real app over HTTP, with fake engines."""
import asyncio
import socket
import sys

import pytest
import uvicorn

from conftest import REPO
from test_service import OWNER, env, go_content  # noqa: F401  (fixture)

sys.path.insert(0, str(REPO / "clients" / "python"))
from karspark_client import JobFailed, Karspark, KarsparkError  # noqa: E402


@pytest.fixture
async def served(env):
    from karspark.app import create_app
    app = create_app(env.k, with_mcp=False)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    await env.until(lambda: server.started)
    env.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    yield env
    server.should_exit = True
    await task


async def test_sdk_image_layers_text_and_control(served, tmp_path):
    env = served
    await go_content(env)
    std = (await env.key("sdk-proj", "standard"))["Authorization"].split()[1]

    def flow():
        ks = Karspark(std, env.url, retries=0)
        job = ks.image("a cat", size="1024x1024")
        assert job.kind == "image" and job.model == "flux2-dev" and job.priority == 2
        saved = job.wait(timeout=10).save(tmp_path / "cat.png")
        assert saved[0].read_bytes().startswith(b"\x89PNG")
        env.clock.advance(61)  # family settle is clock-driven
        lay = ks.layers(saved[0]).wait(timeout=10)                       # local path -> upload -> file_id
        assert lay.state == "succeeded"
        with pytest.raises(KarsparkError) as denied:
            ks.text("hi")
        assert denied.value.status == 403
        ev = [e["state"] for e in job.events()]
        assert ev[0] == "queued" and ev[-1] == "succeeded"
        assert any(m["id"] == "flux2-dev" for m in ks.models())
        with pytest.raises(KarsparkError) as e:
            ks.video("x", duration=99)
        assert e.value.status == 400
        env.clock.advance(61)
        bodies = [{"type": "image", "prompt": "batch-cat"}, {"type": "image", "prompt": "batch-dog"}]
        group = ks.submit_batch(bodies, idempotency_key="sdk-batch")
        assert len(group) == 2
        for item in group:
            assert item.wait(timeout=10).state == "succeeded"
        assert [j.id for j in ks.submit_batch(bodies, idempotency_key="sdk-batch")] == [j.id for j in group]
        voice = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 64
        speech = ks.speech("Hello", model="fish-drama-3", voice=voice, voice_text="Reference")
        assert speech.wait(timeout=10).model == "fish-drama-3"
        env.clock.advance(61)
        env.k.cfg.transcription_validated = True
        transcript = ks.transcribe(voice, language="te").wait(timeout=10)
        assert transcript.text == "హలో వరల్డ్."
        assert transcript.transcript["quality"]["status"] == "unreviewed"
        pair = ks.submit_batch([{"type": "transcription", "audio": voice, "language": "en"},
                                {"type": "video", "prompt": "silent clip", "audio": "none"}],
                               idempotency_key="sdk-asr-video")
        assert pair[0].wait(timeout=10).text == "Hello, world."
        env.clock.advance(61)
        assert pair[1].wait(timeout=10).state == "succeeded"  # video's audio enum was not treated as a file
        spk = ks.speaker_similarity(voice, [voice, voice], labels=["s11", "s37"]).wait(timeout=10)
        assert [t["label"] for t in spk.speaker_scores["takes"]] == ["s11", "s37"]
        sent = env.comfy.jobs[spk.id]["body"]
        assert sent["inputs"]["reference"].startswith("reference.") and len(sent["inputs"]["takes"]) == 2
        mixed = ks.submit_batch([{"type": "speaker_similarity", "reference": voice, "takes": [voice]}])
        assert mixed[0].wait(timeout=10).speaker_scores["summary"]["takes"] == 1
        env.clock.advance(61)
        talk = ks.talking_video("he says hi", voice, image=b"\x89PNG\r\n\x1a\n" + b"0" * 64, speaker="the man")
        assert talk.wait(timeout=10).kind == "talking_video"     # audio and image were uploaded as files
        sent = env.comfy.jobs[talk.id]["body"]
        assert set(sent["inputs"]) == {"image", "audio"}
        return ks

    ks = await asyncio.to_thread(flow)

    env.clock.advance(61)
    env.comfy.steps = 400
    job = await asyncio.to_thread(ks.image, "slow")
    await env.until(lambda: env.comfy.jobs.get(job.id, {}).get("step", 0) >= 2)
    await asyncio.to_thread(job.pause)
    j = await asyncio.to_thread(job.wait, 5)                               # returns on a user pause
    assert j.state == "paused" and j.paused_by == "user"
    await asyncio.to_thread(job.cancel)
    with pytest.raises(JobFailed):
        await asyncio.to_thread(job.wait, 5)
    with pytest.raises(KarsparkError) as e:
        await asyncio.to_thread(Karspark("sk-wrong", env.url, retries=0).status)
    assert e.value.status == 401


async def test_sdk_music_saves_audio_and_receipt(served, tmp_path):
    def flow():
        with Karspark(OWNER, served.url, retries=0) as ks:
            job = ks.music("Piano and low strings", duration=15, bpm=72, keyscale="D minor", seed=42).wait(timeout=10)
            assert job.model == "acestep-v15-xl-base"
            assert job.data["params"]["keyscale"] == "D minor"
            files = job.save(tmp_path / "cue")
            assert {f.name for f in files} == {"music.wav", "receipt.json"}
    await asyncio.to_thread(flow)


async def test_sdk_studio_uses_uploaded_video_and_plate_for_single_and_batch(served, tmp_path):
    clip = tmp_path / "camera.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)
    plate = tmp_path / "background.png"
    plate.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)

    def flow():
        with Karspark(OWNER, served.url, retries=0) as ks:
            neutral = ks.studio_video(clip, plate).wait(timeout=10)
            cool, = ks.submit_batch([{"type": "studio_video", "video": clip, "background": plate,
                                     "grade": "cool", "lighting_match": "off", "background_scale": 2}])
            for job, grade, match, scale in ((neutral, "neutral", "auto", 1), (cool.wait(timeout=10), "cool", "off", 2)):
                assert job.model == "rvm-mobilenetv3"
                assert job.data["params"] == {"model": job.model, "grade": grade, "lighting_match": match,
                                              "background_scale": scale}
                assert job.save(tmp_path / f"{grade}.mp4")[0].read_bytes() == clip.read_bytes()

    await asyncio.to_thread(flow)


async def test_sdk_studio_reports_multipart_upload_limit(served, tmp_path):
    from dataclasses import replace
    tiers = served.k.keys.tiers
    tiers["standard"] = replace(tiers["standard"], max_upload_mb=1)
    headers = await served.key("small-upload", "standard")
    clip = tmp_path / "camera.mp4"
    with clip.open("wb") as source:
        source.write(b"\x00\x00\x00\x18ftypmp42")
        source.truncate(1024 * 1024 + 1)

    def flow():
        with Karspark(headers["Authorization"].split()[1], served.url, retries=0) as ks:
            with pytest.raises(KarsparkError) as exc:
                ks.studio_video(clip, b"\x89PNG")
            assert exc.value.status == 413

    await asyncio.to_thread(flow)
    assert not served.comfy.runs
    files = (await served.c.get("/v1/files", headers=headers)).json()["data"]
    assert files == []


async def test_sdk_voice_pilot_accepts_uploaded_file_ids(served):
    def flow():
        with Karspark(OWNER, served.url, retries=0) as ks:
            manifest = ks.upload(b"{}", "manifest.json")
            voice = ks.upload(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 64, "voice.wav")
            job = ks.voice_lora(manifest, [voice], seed=15).wait(timeout=10)
            assert job.model == "indicf5-lora" and job.data["params"]["seed"] == 15
            assert job.state == "succeeded"
    await asyncio.to_thread(flow)
