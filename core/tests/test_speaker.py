"""Speaker similarity: real worker scoring/checkpoint logic with injected decode/embed, never a live model,
plus admission over HTTP, batches, MCP and family behaviour with the fake engines."""
import importlib.util
import json

import pytest

from conftest import REPO
from test_service import _is_state, env  # noqa: F401

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 64


@pytest.fixture
def spk(monkeypatch):
    spec = importlib.util.spec_from_file_location("spk_worker_test", REPO / "engines/comfyui/speaker/worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SR", 100)       # 100 samples per second keeps the fixtures tiny
    return module


def voices(segment):
    """Fake embedder input -> embedding: value 1.0 is the reference speaker, 2.0 another speaker,
    0 silence. A window's embedding is the mix of the voiced samples it holds."""
    a = sum(1 for v in segment if v == 1.0)
    b = sum(1 for v in segment if v == 2.0)
    return [float(a), float(b)] if a or b else [1e-6, 1e-6]


def setup(spk, tmp_path, takes, window=3.0, hop=1.5, labels=None):
    job = tmp_path / "job_0000000000000001"
    job.mkdir(exist_ok=True)
    audio = {"ref.wav": [1.0] * 500}
    paths = []
    for i, samples in enumerate(takes):
        audio[f"take{i}.wav"] = samples
    for name, samples in audio.items():
        (tmp_path / name).write_bytes(json.dumps(samples).encode())   # sha256 identity is over these bytes
    paths = [str(tmp_path / f"take{i}.wav") for i in range(len(takes))]
    spec = {"job_dir": str(job), "out": job.name + "/out", "reference": str(tmp_path / "ref.wav"), "takes": paths,
            "labels": labels, "window_s": window, "hop_s": hop, "model": spk.MODEL, "model_revision": spk.REVISION}
    calls = []

    def decoder(path, _max_s):
        return json.loads(open(path, "rb").read())

    def embedder(waves, _spec):
        calls.append(len(waves))
        return [voices(w) for w in waves]
    return spec, job, decoder, embedder, calls


def test_drift_inside_one_take_shows_in_windows_not_only_whole_score(spk, tmp_path):
    good = [1.0] * 2000
    drift = [1.0] * 1200 + [2.0] * 800                       # voice changes at 12 s of a 20 s take
    spec, job, decoder, embedder, _ = setup(spk, tmp_path, [good, drift], labels=["c1-08-s11", "c1-08-s37"])
    assert spk.score(spec, decoder, embedder, tmp_path)["state"] == "succeeded"
    out = json.loads((job / "out/speaker_similarity.json").read_text())
    a, b = out["takes"]
    assert (a["label"], b["label"]) == ("c1-08-s11", "c1-08-s37")
    assert a["score"] == pytest.approx(1) and a["min_segment_score"] == pytest.approx(1)
    assert .5 < b["score"] < .95                              # the whole take only dips
    assert b["min_segment_score"] == pytest.approx(0, abs=1e-3)   # a window entirely in the other voice
    assert b["min_segment_start_s"] >= 12
    assert b["segments"][0]["start_s"] == 0 and b["segments"][-1]["end_s"] == 20   # every second is covered
    assert out["summary"]["takes"] == 2 and out["summary"]["score_min"] == b["score"]
    assert out["model_revision"] == spk.REVISION and "Not calibrated" in out["scoring"]


def test_quiet_windows_do_not_set_the_minimum_and_short_takes_are_one_window(spk, tmp_path):
    take = [1.0] * 600 + [0.0] * 600                         # trailing silence would score ~0 if counted
    spec, job, decoder, embedder, _ = setup(spk, tmp_path, [take, [1.0] * 150])
    spk.score(spec, decoder, embedder, tmp_path)
    first, short = json.loads((job / "out/speaker_similarity.json").read_text())["takes"]
    assert any(g["quiet"] for g in first["segments"])
    assert first["min_segment_score"] == pytest.approx(1)
    assert [(g["start_s"], g["end_s"]) for g in short["segments"]] == [(0, 1.5)]
    assert spk.plan_windows(1000, 3, 1.5, sr=100)[-1] == (700, 1000)
    assert spk.plan_windows(1050, 3, 1.5, sr=100)[-1] == (750, 1050)


def test_pause_resume_reuses_scored_takes_and_checkpoint_identity(spk, tmp_path):
    spec, job, decoder, embedder, calls = setup(spk, tmp_path, [[1.0] * 600, [1.0] * 600])
    real = embedder

    def pausing(waves, s):
        if len(calls) == 3:                                  # reference, take 0 whole, take 0 windows: then pause
            (job / "PAUSE").touch()
        return real(waves, s)
    assert spk.score(spec, decoder, pausing, tmp_path) == {"state": "paused"}
    assert (job / "ckpt/speaker/take_00000.json").exists()
    assert not (job / "ckpt/speaker/take_00001.json").exists()
    (job / "PAUSE").unlink()
    before = len(calls)
    assert spk.score(spec, decoder, embedder, tmp_path)["state"] == "succeeded"
    assert len(calls) - before == 3                          # reference + take 1 only; take 0 was reused
    with pytest.raises(ValueError, match="checkpoint does not match"):
        spk.score({**spec, "window_s": 2.0}, decoder, embedder, tmp_path)
    (tmp_path / "take1.wav").write_bytes(b"[2.0, 2.0]")
    with pytest.raises(ValueError, match="checkpoint does not match"):
        spk.score(spec, decoder, embedder, tmp_path)


def test_pause_before_start_and_bad_specs_never_decode(spk, tmp_path):
    spec, job, decoder, embedder, _ = setup(spk, tmp_path, [[1.0] * 600])
    (job / "PAUSE").touch()

    def forbidden(*_):
        raise AssertionError("must not decode or embed")
    assert spk.score(spec, forbidden, forbidden, tmp_path) == {"state": "paused"}
    (job / "PAUSE").unlink()
    with pytest.raises(ValueError, match="pinned revision"):
        spk.score({**spec, "model_revision": "x"}, forbidden, forbidden, tmp_path)
    with pytest.raises(ValueError, match="labels must match"):
        spk.score({**spec, "labels": ["a", "b"]}, forbidden, forbidden, tmp_path)
    short = {**spec, "reference": str(tmp_path / "take0.wav")}
    (tmp_path / "take0.wav").write_bytes(b"[1.0]")
    with pytest.raises(ValueError, match="at least 3 seconds"):
        spk.score(short, decoder, embedder, tmp_path)
    assert not (job / "out/speaker_similarity.json").exists()


def test_graph_validation_limits():
    import importlib
    wf = importlib.import_module("karspark.api_common").workflows()
    ctx = {"job_dir": "/jobs/j", "run_id": "r", "out": "j/out"}
    ok = wf.build("speaker_similarity", {}, {"reference": "j/in/reference.wav", "takes": ["j/in/takes_0.wav"]}, ctx)
    assert ok["model"] == "ecapa-voxceleb" and ok["window_s"] == 3.0 and ok["hop_s"] == 1.5
    assert ok["takes"] == ["/jobs/j/in/takes_0.wav"] and ok["model_dir"] == "/models/audio/ecapa-voxceleb"
    bad = [({}, {"takes": ["t"]}, "reference"),
           ({}, {"reference": "r"}, "takes must list"),
           ({}, {"reference": "r", "takes": ["t"] * 501}, "takes must list"),
           ({"labels": ["a", "b"]}, {"reference": "r", "takes": ["t"]}, "labels"),
           ({"window_s": 30}, {"reference": "r", "takes": ["t"]}, "window_s"),
           ({"hop_s": 4}, {"reference": "r", "takes": ["t"]}, "hop_s"),
           ({"model": "lama"}, {"reference": "r", "takes": ["t"]}, "can't do speaker_similarity")]
    for params, inputs, message in bad:
        with pytest.raises(wf.WorkflowError, match=message):
            wf.build("speaker_similarity", params, inputs, ctx)


async def test_speaker_similarity_http_batch_ownership_and_no_family_eviction(env):
    std = await env.key("spk-project", "standard")
    other = await env.key("spk-other", "standard")
    ref = (await env.c.post("/v1/files", files={"file": ("ref.wav", WAV, "audio/wav")}, headers=std)).json()["file_id"]
    take = (await env.c.post("/v1/files", files={"file": ("c1-08-s37.wav", WAV, "audio/wav")}, headers=std)).json()["file_id"]
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    for body in ({"type": "speaker_similarity", "takes": [take]},
                 {"type": "speaker_similarity", "reference": ref},
                 {"type": "speaker_similarity", "reference": ref, "takes": [take], "labels": ["a", "b"]},
                 {"type": "speaker_similarity", "reference": "data:image/png;base64,iVBORw0KGgowMDAw", "takes": [take]}):
        assert (await env.c.post("/v1/jobs", json=body, headers=std)).status_code == 400, body
    assert (await env.c.post("/v1/jobs", json={"type": "speaker_similarity", "reference": ref, "takes": [take]},
                             headers=other)).status_code == 404          # another project's files
    image = (await env.c.post("/v1/jobs", json={"type": "image", "prompt": "a cat", "model": "flux3-klein"},
                              headers=std)).json()
    await env.until(lambda: _is_state(env, image["id"], "succeeded"))
    frees = env.comfy.frees
    body = {"jobs": [{"type": "speaker_similarity", "reference": ref, "takes": [take, take, take],
                      "labels": ["c1-08-s11", "c1-08-s23", "c1-08-s37"]},
                     {"type": "speaker_similarity", "reference": ref, "takes": [take], "window_s": 2, "hop_s": 1}],
            "idempotency_key": "spk-pair"}
    result = await env.c.post("/v1/jobs/batch", json=body, headers=std)
    assert result.status_code == 201, result.text
    group = result.json()["data"]
    for job in group:
        done = (await env.c.get(f"/v1/jobs/{job['id']}/wait?timeout=5", headers=std)).json()
        assert done["state"] == "succeeded", done
        assert done["model"] == "ecapa-voxceleb"
        output = next(o for o in done["outputs"] if o["name"] == "speaker_similarity.json")
        assert (await env.c.get(output["url"], headers=other)).status_code == 404
        scores = (await env.c.get(output["url"], headers=std)).json()
        assert len(scores["takes"]) == len(job["params"].get("labels") or [None])
    sent = env.comfy.jobs[group[0]["id"]]["body"]
    assert sent["inputs"] == {"reference": "reference.wav", "takes": ["takes_0.wav", "takes_1.wav", "takes_2.wav"]}
    assert sent["params"]["labels"][2] == "c1-08-s37"
    assert env.comfy.frees == frees                           # flux3-klein stays cached: utility family
    assert env.k.sched.state.current == "content"
    models = {m["id"]: m for m in env.k.svc.models()}
    assert models["ecapa-voxceleb"]["default_for"] == ["speaker_similarity"]
