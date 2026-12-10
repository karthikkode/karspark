#!/usr/bin/env python3
"""On-demand, offline Indic-Transcribe worker. One request/reply per JSON line.

The adapter owns this process. Core's shared GPU reservation covers decoding, model loading,
inference and confirmed process termination. Completed chunks are fsynced before a pause reply.
Imports of model libraries are lazy so lifecycle checks need no model, GPU or third-party packages.
"""
from array import array
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

SR = 16000
MAX_SECONDS = 3600
REVISION = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"
_model = None


def atomic_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def decode_audio(path):
    """Decode float32 without requantization; match the upstream sinc_interp_hann resampler."""
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, "/opt/asr/upstream")
    from feature_extraction_indic_canary import IndicCanaryFeatureExtractor
    try:
        info = sf.info(path)
        if not 8000 <= info.samplerate <= 192000 or not 1 <= info.channels <= 2:
            raise ValueError("transcription requires mono/stereo audio at 8–192 kHz")
        if info.frames > MAX_SECONDS * info.samplerate:
            raise ValueError(f"transcription audio exceeds {MAX_SECONDS} seconds; split the source file")
        if info.frames <= 0:
            raise ValueError("invalid or empty transcription audio")
        wav, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError("invalid or empty transcription audio") from exc
    mono = torch.from_numpy(wav.mean(axis=1, dtype=np.float32))
    if not bool(torch.isfinite(mono).all()):
        raise ValueError("transcription audio contains non-finite samples")
    # This is the exact audited upstream implementation, including its rounding/trim policy.
    resampled = IndicCanaryFeatureExtractor().resample(mono, rate)
    pcm = array("f")
    pcm.frombytes(resampled.contiguous().numpy().tobytes())
    if not pcm or len(pcm) > MAX_SECONDS * SR:
        raise ValueError("invalid or overlong transcription audio")
    return pcm


def plan_chunks(pcm, sr=SR):
    """Match upstream silence cuts, retaining every source sample and marking hard cuts.

    Energy decisions use 30 ms frames, a global 25 dB threshold, >=250 ms pauses and cuts
    near 25 s (minimum 5 s, maximum 30 s). Windows are NOT acoustic word timestamps.
    """
    if len(pcm) == 0:
        return []
    hop = max(1, int(sr * .03))
    levels = [math.sqrt(max(sum(v * v for v in pcm[i:i + hop]) / hop, 1e-12))
              for i in range(0, len(pcm) // hop * hop, hop)]
    threshold = max(levels, default=0) * 10 ** (-25 / 20)
    quiet_start, cuts = None, []
    for i, level in enumerate([*levels, float("inf")]):
        if level < threshold:
            if quiet_start is None:
                quiet_start = i
        elif quiet_start is not None:
            if i - quiet_start >= int(.25 * sr / hop):
                cuts.append((quiet_start + i) // 2 * hop)
            quiet_start = None
    start, windows = 0, []
    while start < len(pcm):
        end = min(start + 30 * sr, len(pcm))
        hard = False
        if end < len(pcm):
            usable = [cut for cut in cuts if start + 5 * sr < cut < end]
            if usable:
                end = min(usable, key=lambda cut: abs(cut - start - 25 * sr))
            else:
                hard = True
        windows.append({"start_sample": start, "end_sample": end, "hard_cut_after": hard})
        start = end
    return windows


SCRIPTS = {"en": "Latin", "te": "Telugu", "hi": "Devanagari"}  # language -> output script


def flags_for(text, language):
    flags = []
    words = text.split()
    if not words:
        flags.append("empty_transcript")
    for width in range(1, min(9, len(words) // 4 + 1)):
        if any(words[i:i + width] * 4 == words[i:i + width * 4]
               for i in range(len(words) - width * 4 + 1)):
            flags.append("repeated_phrase")
            break
    if language == "en" and any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        flags.append("unexpected_telugu_script")
    return flags


class PauseRequested(Exception):
    pass


def recognize(samples, language, spec):
    global _model
    import numpy as np
    import torch
    if _model is None:
        if not torch.cuda.is_available():
            raise RuntimeError("transcription requires the recipe's CUDA device")
        # Bound fresh activation independently of an asynchronous Comfy cache-free response.
        import time
        deadline = time.monotonic() + 60
        while True:
            if (Path(spec["job_dir"]) / "PAUSE").exists():
                raise PauseRequested()
            available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:")) / 1048576
            if available >= 16:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("transcription needs 16 GiB whole-box available memory before activation")
            time.sleep(.2)
        sys.path.insert(0, "/opt/asr/upstream")
        from indic_transcribe import IndicTranscribe
        _model = IndicTranscribe.from_pretrained(spec["model_dir"], device="cuda", dtype=torch.bfloat16,
                                                max_seconds=30)
    if (Path(spec["job_dir"]) / "PAUSE").exists():
        raise PauseRequested()
    original_generate = _model.model.generate
    def checked_generate(*args, **kwargs):
        tokens = original_generate(*args, **kwargs)
        prompt_length = kwargs["decoder_input_ids"].shape[-1]
        if _model.tokenizer.eos_id not in tokens[0, prompt_length:].tolist():
            raise ValueError("transcription reached its decoding limit without EOS; shorter source chunks are required")
        return tokens
    # Keep the pinned wrapper's preprocessing, prompt and decoding unchanged; inspect raw completion
    # tokens before its text-only return would hide a length-limit truncation. One request per process.
    _model.model.generate = checked_generate
    try:
        return _model(np.asarray(samples, dtype=np.float32), lang=language, mode="native", do_sample=False)
    finally:
        _model.model.generate = original_generate


def transcribe(spec, decoder=decode_audio, recognizer=recognize, output_root=Path("/jobs")):
    if spec.get("language") not in SCRIPTS or spec.get("model") != "indic-transcribe-core":
        raise ValueError("expected Indic-Transcribe Core with explicit language en, te or hi")
    if spec.get("model_revision") != REVISION:
        raise ValueError("transcription model revision does not match this worker")
    d, language = Path(spec["job_dir"]), spec["language"]
    if (d / "PAUSE").exists():
        return {"state": "paused"}
    pcm = decoder(spec["audio"])
    if not pcm:
        raise ValueError("empty transcription audio")
    windows = plan_chunks(pcm, SR)
    identity = {"schema": 1, "model_revision": REVISION, "language": language,
                "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(), "windows": windows}
    ckpt = d / "ckpt" / "transcription"
    manifest = ckpt / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("transcription checkpoint does not match audio, language or model revision")
    else:
        write_json(manifest, identity)
    chunks = []
    for i, window in enumerate(windows):
        saved = ckpt / f"chunk_{i:05d}.json"
        if (d / "PAUSE").exists():
            return {"state": "paused"}
        if saved.exists():
            chunk = json.loads(saved.read_text())
            if any(chunk.get(k) != v for k, v in window.items()) or not isinstance(chunk.get("raw_text"), str):
                raise ValueError(f"invalid transcription checkpoint for chunk {i}")
        else:
            samples = pcm[window["start_sample"]:window["end_sample"]]
            peak = max(abs(v) for v in samples)
            if peak:
                try:
                    text = recognizer(samples, language, spec)
                except PauseRequested:
                    return {"state": "paused"}
                if not isinstance(text, str):
                    raise ValueError("transcription backend returned an invalid transcript")
            else:
                text = ""
            flags = flags_for(text, language)
            if peak == 0:
                flags.append("silent_audio")
            elif peak < .003:
                flags.append("low_audio_level")
            if window["hard_cut_after"]:
                flags.append("hard_chunk_boundary")
            chunk = {**window, "index": i, "start_s": window["start_sample"] / SR,
                     "end_s": window["end_sample"] / SR, "raw_text": text, "quality_flags": flags}
            write_json(saved, chunk)
        chunks.append(chunk)
        write_json(d / "progress.json", {"stage": "transcription", "step": i + 1, "total": len(windows)})
        if (d / "PAUSE").exists():
            return {"state": "paused"}
    text = "\n".join(c["raw_text"].strip() for c in chunks)
    result = {"schema_version": 1, "model": spec["model"], "model_revision": REVISION,
              "language": language, "output_script": SCRIPTS[language],
              "sample_rate": SR, "duration_s": len(pcm) / SR, "text": text, "chunks": chunks,
              "quality": {"status": "unreviewed", "flags": sorted({f for c in chunks for f in c["quality_flags"]})},
              "preprocessing": "Float32 mono; upstream torchaudio sinc_interp_hann resampling; no PCM requantization.",
              "timing": "Source chunk windows only; not word alignment or edit boundaries."}
    out = output_root / spec["out"]
    write_json(out / "transcript.json", result)
    atomic_write(out / "transcript.txt", (text + "\n").encode())
    return {"state": "succeeded", "outputs": [f'{spec["out"]}/transcript.txt',
                                               f'{spec["out"]}/transcript.json']}


def release_scratch():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def main():
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr  # model-library diagnostics cannot corrupt the JSON-line protocol
    for line in sys.stdin:
        try:
            spec = json.loads(line)
            if spec.get("cmd") != "transcribe":
                raise ValueError("unknown command")
            reply = transcribe(spec)
        except Exception as exc:
            traceback.print_exc()
            reply = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        finally:
            release_scratch()
        protocol.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
