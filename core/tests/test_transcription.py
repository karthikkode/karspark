"""Public ASR admission and real checkpoint logic with an injected recognizer, never a live model."""
from array import array
import importlib.util
import json

import pytest

from conftest import REPO
from test_service import env  # noqa: F401


@pytest.fixture
def asr(monkeypatch):
    spec = importlib.util.spec_from_file_location("asr_worker_test", REPO / "engines/comfyui/asr/worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SR", 100)
    return module


def spec_for(asr, tmp_path, language="te"):
    job = tmp_path / "job_0000000000000001"
    job.mkdir()
    return {"job_dir": str(job), "out": job.name + "/out", "audio": "unused.wav", "language": language,
            "model": "indic-transcribe-core", "model_revision": asr.REVISION}


def test_asr_pause_resume_keeps_raw_chunks_and_covers_every_sample(asr, tmp_path):
    spec = spec_for(asr, tmp_path)
    d = tmp_path / "job_0000000000000001"
    pcm = array("h", [1000] * 6500)
    seen = []

    def recognize(samples, language, _):
        seen.append(len(samples))
        assert language == "te"
        if len(seen) == 1:
            (d / "PAUSE").touch()
        return "  పేర్లు 42 కాదు.  "

    assert asr.transcribe(spec, lambda _: pcm, recognize, tmp_path)["state"] == "paused"
    checkpoint = d / "ckpt/transcription/chunk_00000.json"
    assert json.loads(checkpoint.read_text())["raw_text"] == "  పేర్లు 42 కాదు.  "
    (d / "PAUSE").unlink()
    assert asr.transcribe(spec, lambda _: pcm, recognize, tmp_path)["state"] == "succeeded"
    assert seen == [3000, 3000, 500]  # first chunk was reused, not inferred twice
    output = json.loads((d / "out/transcript.json").read_text())
    assert output["quality"]["status"] == "unreviewed"
    assert "hard_chunk_boundary" in output["quality"]["flags"]
    assert sum(c["end_sample"] - c["start_sample"] for c in output["chunks"]) == len(pcm)
    assert output["chunks"][0]["raw_text"] == "  పేర్లు 42 కాదు.  "
    assert "not word alignment" in output["timing"]


def test_asr_pause_before_start_and_checkpoint_identity(asr, tmp_path):
    spec = spec_for(asr, tmp_path)
    d = tmp_path / "job_0000000000000001"
    (d / "PAUSE").touch()
    def forbidden(*_):
        raise AssertionError("must not decode or infer")
    assert asr.transcribe(spec, forbidden, forbidden, tmp_path) == {"state": "paused"}
    (d / "PAUSE").unlink()
    pcm = array("h", [1000] * 100)
    asr.transcribe(spec, lambda _: pcm, lambda *_: "టెస్ట్", tmp_path)
    with pytest.raises(ValueError, match="checkpoint does not match"):
        asr.transcribe({**spec, "language": "en"}, lambda _: pcm, forbidden, tmp_path)
    with pytest.raises(ValueError, match="checkpoint does not match"):
        asr.transcribe(spec, lambda _: array("h", [2000] * 100), forbidden, tmp_path)


def test_asr_prefers_pause_and_flags_repetition_without_rewriting(asr, tmp_path):
    pcm = array("h", [1000] * 2400 + [0] * 100 + [1000] * 4000)
    windows = asr.plan_chunks(pcm, sr=100)
    assert windows[0]["end_sample"] == 2448 and not windows[0]["hard_cut_after"]
    assert all(a["end_sample"] == b["start_sample"] for a, b in zip(windows, windows[1:]))
    spec = spec_for(asr, tmp_path)
    text = "అది కాదు అది కాదు అది కాదు అది కాదు"
    asr.transcribe(spec, lambda _: array("h", [1000] * 100), lambda *_: text, tmp_path)
    output = json.loads((tmp_path / spec["out"] / "transcript.json").read_text())
    assert output["text"] == text
    assert output["quality"]["flags"] == ["repeated_phrase"]


def test_asr_silence_and_failed_chunk_never_publish_partial_success(asr, tmp_path):
    spec = spec_for(asr, tmp_path)
    def forbidden(*_):
        raise AssertionError("silence must not invoke the recognizer")
    asr.transcribe(spec, lambda _: array("h", [0] * 100), forbidden, tmp_path)
    output = json.loads((tmp_path / spec["out"] / "transcript.json").read_text())
    assert output["text"] == "" and "silent_audio" in output["quality"]["flags"]
    other = tmp_path / "other"
    other.mkdir()
    spec = spec_for(asr, other)
    def fail(*_):
        raise RuntimeError("recognizer failed")
    with pytest.raises(RuntimeError, match="recognizer failed"):
        asr.transcribe(spec, lambda _: array("h", [1000] * 100), fail, other)
    assert not (other / spec["out"] / "transcript.json").exists()


def test_asr_rejects_token_cap_completion_and_restores_backend(asr, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(asarray=lambda samples, **_: samples, float32="f32"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    class Tokens:
        def __init__(self, ids):
            self.ids = ids
        def __getitem__(self, _):
            return self
        def tolist(self):
            return self.ids
    class Recognizer:
        def __init__(self):
            self.ids = [19, 20]  # no EOS: must not become successful text
            self.model = SimpleNamespace(generate=lambda **_: Tokens(self.ids))
            self.tokenizer = SimpleNamespace(eos_id=3)
        def __call__(self, *_args, **_kwargs):
            self.model.generate(decoder_input_ids=SimpleNamespace(shape=(1, 10)))
            return "raw output"
    backend = Recognizer()
    monkeypatch.setattr(asr, "_model", backend)
    original = backend.model.generate
    with pytest.raises(ValueError, match="decoding limit without EOS"):
        asr.recognize([.1], "en", {"job_dir": str(tmp_path)})
    assert backend.model.generate is original
    backend.ids = [19, 3]
    assert asr.recognize([.1], "en", {"job_dir": str(tmp_path)}) == "raw output"
    assert backend.model.generate is original


async def test_transcription_http_batch_language_ownership_and_slot(env):
    env.k.cfg.transcription_validated = True  # exercise normal admission with fake, approved models
    standard = await env.key("asr-project", "standard")
    other = await env.key("asr-other", "standard")
    audio = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IA=="
    for body in ({"type": "transcription", "audio": audio},
                 {"type": "transcription", "audio": audio, "language": "auto"},
                 {"type": "transcription", "language": "te"}):
        assert (await env.c.post("/v1/jobs", json=body, headers=standard)).status_code == 400
    body = {"jobs": [{"type": "transcription", "audio": audio, "language": lang} for lang in ("en", "te")],
            "idempotency_key": "asr-pair"}
    result = await env.c.post("/v1/jobs/batch", json=body, headers=standard)
    assert result.status_code == 201, result.text
    group = result.json()["data"]
    replay = (await env.c.post("/v1/jobs/batch", json=body, headers=standard)).json()["data"]
    assert [j["id"] for j in group] == [j["id"] for j in replay]
    for job in group:
        done = (await env.c.get(f"/v1/jobs/{job['id']}/wait?timeout=5", headers=standard)).json()
        assert done["state"] == "succeeded", done
        output = next(o for o in done["outputs"] if o["name"] == "transcript.json")
        assert (await env.c.get(output["url"], headers=other)).status_code == 404
        transcript = (await env.c.get(output["url"], headers=standard)).json()
        assert transcript["language"] == job["params"]["language"]
    assert env.k.sched.state.current == "content"
    assert all(j["model"] == "indic-transcribe-core" for j in group)


async def test_unvalidated_transcription_cannot_enter_project_pipeline(env):
    env.k.cfg.transcription_validated = False
    standard = await env.key("asr-project", "standard")
    body = {"type": "transcription", "audio": "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IA==", "language": "te"}
    denied = await env.c.post("/v1/jobs", json=body, headers=standard)
    assert denied.status_code == 503
    denied_batch = await env.c.post("/v1/jobs/batch", json={"jobs": [body]}, headers=standard)
    assert denied_batch.status_code == 503
    assert await env.k.jobs.count_open((await env.k.keys.verify(standard["Authorization"].split()[1])).key_id) == 0
    owner_job = await env.c.post("/v1/jobs", json=body, headers=env.owner)
    assert owner_job.status_code == 201
    candidate = next(m for m in env.k.svc.models() if m["id"] == "indic-transcribe-core")
    assert candidate["validation_only"] is True


def test_scoring_exposes_deletions_numbers_and_scripts():
    spec = importlib.util.spec_from_file_location("asr_scoring", REPO / "scripts/score-transcriptions.py")
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    assert scoring.edits(["do", "not", "pay", "42"], ["do", "pay", "43"]) == {
        "errors": 2, "substitutions": 1, "deletions": 1, "insertions": 0, "reference_units": 4, "error_rate": .5}
    assert scoring.normalize("DON'T pay 42.") == "dont pay 42"
    assert scoring.normalize("42") != scoring.normalize("forty two")
    assert scoring.normalize("time") != scoring.normalize("టైమ్")
    assert scoring.edits([], ["hallucination"])["insertions"] == 1
    assert scoring.edits([], ["hallucination"])["error_rate"] is None


def test_hindi_is_accepted_and_written_in_devanagari(asr, tmp_path):
    spec = spec_for(asr, tmp_path, language="hi")
    d = tmp_path / "job_0000000000000001"
    seen = []

    def recognize(samples, language, _):
        seen.append(language)
        return "नमस्ते दोस्तों"

    assert asr.transcribe(spec, lambda _: array("h", [1000] * 100), recognize, tmp_path)["state"] == "succeeded"
    output = json.loads((d / "out/transcript.json").read_text())
    assert seen == ["hi"]
    assert output["output_script"] == "Devanagari"
    assert output["text"] == "नमस्ते दोस्तों"
