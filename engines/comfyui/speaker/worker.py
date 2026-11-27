#!/usr/bin/env python3
"""On-demand, offline speaker-similarity worker (SpeechBrain ECAPA-TDNN, VoxCeleb). One request/reply per JSON line.

The adapter starts this process for one job and stops it when the job ends, so nothing stays resident
next to Fish or a ComfyUI family. Core's shared media reservation covers decoding, loading, inference and
the confirmed process exit. Each finished take is fsynced as a checkpoint before a pause reply, so a resumed
job only scores the takes it has not scored yet. Model imports are lazy: lifecycle checks need no model,
GPU or third-party packages.

Scores are cosine similarities between speaker embeddings of the reference and each take (whole take, and
sliding windows inside it). They are not calibrated probabilities. Compare a take against its siblings and
against thresholds set from known-good takes of the same reference.
"""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

SR = 16000
MODEL = "ecapa-voxceleb"
REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"   # speechbrain/spkrec-ecapa-voxceleb
MAX_TAKE_S = 600
MIN_REFERENCE_S, MAX_REFERENCE_S = 3, 300
QUIET_DB = 30          # a 30 ms frame is speech when within this many dB of the take's loudest frame
MIN_SPEECH_FRACTION = .3
BATCH = 32
MEMORY_GIB = 4         # whole-box available memory required before CUDA activation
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def decode_audio(path, max_seconds):
    """Float32 mono at 16 kHz: soundfile decode, channel mean, torchaudio sinc_interp_hann resampling
    (what SpeechBrain's own audio normaliser does). Returns a 1-D float32 torch tensor."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    try:
        info = sf.info(path)
        if not 8000 <= info.samplerate <= 192000 or not 1 <= info.channels <= 2:
            raise ValueError("speaker check requires mono/stereo audio at 8–192 kHz")
        if info.frames <= 0:
            raise ValueError("empty audio")
        if info.frames > max_seconds * info.samplerate:
            raise ValueError(f"audio exceeds {max_seconds} seconds")
        wav, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError("audio can't be decoded") from exc
    mono = torch.from_numpy(wav.mean(axis=1, dtype=np.float32))
    if not bool(torch.isfinite(mono).all()):
        raise ValueError("audio contains non-finite samples")
    if rate != SR:
        mono = torchaudio.functional.resample(mono, rate, SR)
    return mono.contiguous()


def speech_mask(levels):
    """Per-frame speech flags from 30 ms RMS levels: within QUIET_DB of the loudest frame."""
    top = max(levels, default=0.0)
    if top <= 0:
        return [False] * len(levels)
    floor = top * 10 ** (-QUIET_DB / 20)
    return [lv >= floor for lv in levels]


def frame_levels(samples, sr=None):
    """30 ms RMS levels. Torch tensors are reduced on the tensor; plain sequences (tests) in Python."""
    sr = sr or SR
    hop = max(1, int(sr * .03))
    n = len(samples) // hop
    if hasattr(samples, "unfold"):
        frames = samples[:n * hop].reshape(n, hop).double()
        return frames.pow(2).mean(dim=1).sqrt().tolist(), hop
    out = []
    for i in range(n):
        chunk = samples[i * hop:(i + 1) * hop]
        out.append(math.sqrt(max(sum(float(v) * float(v) for v in chunk) / hop, 0.0)))
    return out, hop


def plan_windows(n_samples, window, hop, sr=None):
    """Window starts covering the whole take; the last window ends at the take's end. A take shorter than
    one window is a single window. Returns [(start_sample, end_sample)]."""
    sr = sr or SR
    w, h = int(round(window * sr)), int(round(hop * sr))
    if n_samples <= w:
        return [(0, n_samples)]
    starts = list(range(0, n_samples - w + 1, h))
    if starts[-1] + w < n_samples:
        starts.append(n_samples - w)
    return [(s, s + w) for s in starts]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-12)


class PauseRequested(Exception):
    pass


def _wait_for_memory(job_dir):
    deadline = time.monotonic() + 60
    while True:
        if (Path(job_dir) / "PAUSE").exists():
            raise PauseRequested()
        available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:")) / 1048576
        if available >= MEMORY_GIB:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"speaker check needs {MEMORY_GIB} GiB whole-box available memory before activation")
        time.sleep(.2)


def load_model(spec):
    """SpeechBrain's spkrec-ecapa-voxceleb inference path: Fbank(80) -> sentence mean norm -> ECAPA_TDNN.
    Weights from the pinned, converted safetensors; strict load. No hyperparams/Hub code runs."""
    global _model
    if _model is not None:
        return _model
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("speaker check requires the recipe's CUDA device")
    _wait_for_memory(spec["job_dir"])
    from safetensors.torch import load_file
    model = new_ecapa()
    model.load_state_dict(load_file(os.path.join(spec["model_dir"], "embedding_model.safetensors")), strict=True)
    _model = build_modules(model, "cuda")
    return _model


def new_ecapa():
    """The architecture in the pinned hyperparams.yaml (ECAPA big, 192-d embeddings)."""
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    return ECAPA_TDNN(80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1],
                      dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)


def build_modules(ecapa, device):
    """The inference modules around a loaded ECAPA_TDNN (also used by the image's CPU parity check)."""
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    return {"features": Fbank(n_mels=80).to(device).eval(),
            "norm": InputNormalization(norm_type="sentence", std_norm=False).to(device).eval(),
            "ecapa": ecapa.to(device).eval(), "device": device}


def embed(waves, spec):
    """Equal-length 1-D waveforms (torch, CPU) -> list of embedding lists (192 floats each)."""
    import torch
    m = load_model(spec)
    with torch.inference_mode():
        wavs = torch.stack(list(waves)).to(m["device"]).float()
        lens = torch.ones(wavs.shape[0], device=wavs.device)
        feats = m["norm"](m["features"](wavs), lens)
        emb = m["ecapa"](feats, lens).squeeze(1)
        return emb.float().cpu().tolist()


def _validate(spec):
    if spec.get("model") != MODEL or spec.get("model_revision") != REVISION:
        raise ValueError("expected ecapa-voxceleb at the worker's pinned revision")
    takes = spec.get("takes")
    if not isinstance(takes, list) or not takes:
        raise ValueError("takes must be a nonempty list")
    labels = spec.get("labels") or [None] * len(takes)
    if len(labels) != len(takes):
        raise ValueError("labels must match takes")
    window, hop = float(spec["window_s"]), float(spec["hop_s"])
    if not (0 < hop <= window):
        raise ValueError("bad window/hop")
    return takes, labels, window, hop


def score(spec, decoder=decode_audio, embedder=embed, output_root=Path("/jobs")):
    takes, labels, window, hop = _validate(spec)
    d = Path(spec["job_dir"])
    if (d / "PAUSE").exists():
        return {"state": "paused"}
    identity = {"schema": 1, "model_revision": REVISION, "window_s": window, "hop_s": hop,
                "reference_sha256": sha256_file(spec["reference"]),
                "takes_sha256": [sha256_file(t) for t in takes]}
    ckpt = d / "ckpt" / "speaker"
    manifest = ckpt / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("speaker checkpoint does not match the reference, takes, window or model revision")
    else:
        write_json(manifest, identity)

    try:
        ref = decoder(spec["reference"], MAX_REFERENCE_S)
        if len(ref) < MIN_REFERENCE_S * SR:
            raise ValueError(f"reference must be at least {MIN_REFERENCE_S} seconds")
        ref_emb = embedder([ref], spec)[0]
    except PauseRequested:
        return {"state": "paused"}
    results = []
    for i, (path, label) in enumerate(zip(takes, labels)):
        saved = ckpt / f"take_{i:05d}.json"
        if (d / "PAUSE").exists():
            return {"state": "paused"}
        if saved.exists():
            row = json.loads(saved.read_text())
            if row.get("index") != i or row.get("sha256") != identity["takes_sha256"][i]:
                raise ValueError(f"invalid speaker checkpoint for take {i}")
        else:
            try:
                row = score_take(i, label, path, identity["takes_sha256"][i], ref_emb, window, hop, spec,
                                 decoder, embedder)
            except PauseRequested:
                return {"state": "paused"}
            write_json(saved, row)
        results.append(row)
        write_json(d / "progress.json", {"stage": "speaker_similarity", "step": i + 1, "total": len(takes)})
    scores = sorted(r["score"] for r in results)
    mins = sorted(r["min_segment_score"] for r in results if r["min_segment_score"] is not None)
    result = {"schema_version": 1, "model": MODEL, "model_revision": REVISION, "sample_rate": SR,
              "window_s": window, "hop_s": hop,
              "reference": {"duration_s": round(len(ref) / SR, 3)},
              "summary": {"takes": len(results), "score_min": scores[0], "score_median": _median(scores),
                          "score_max": scores[-1],
                          "min_segment_score_min": mins[0] if mins else None,
                          "min_segment_score_median": _median(mins) if mins else None},
              "takes": results,
              "scoring": ("Cosine similarity of ECAPA-TDNN speaker embeddings (-1..1, higher = more alike). "
                          "score is the whole take; segments are sliding windows, quiet ones excluded from "
                          "min_segment_score. Not calibrated: set thresholds from known-good takes of this reference.")}
    out = output_root / spec["out"]
    write_json(out / "speaker_similarity.json", result)
    return {"state": "succeeded", "outputs": [f'{spec["out"]}/speaker_similarity.json']}


def _median(values):
    n = len(values)
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


def score_take(i, label, path, digest, ref_emb, window, hop, spec, decoder, embedder):
    wav = decoder(path, MAX_TAKE_S)
    n = len(wav)
    levels, frame = frame_levels(wav)
    speech = speech_mask(levels)
    whole = round(cosine(ref_emb, embedder([wav], spec)[0]), 4)
    windows = plan_windows(n, window, hop)
    segments = []
    for b in range(0, len(windows), BATCH):
        if (Path(spec["job_dir"]) / "PAUSE").exists():
            raise PauseRequested()
        part = windows[b:b + BATCH]
        embs = embedder([wav[s:e] for s, e in part], spec)
        for (s, e), emb in zip(part, embs):
            flags = speech[s // frame:max(s // frame + 1, e // frame)]
            fraction = sum(flags) / len(flags) if flags else 0.0
            segments.append({"start_s": round(s / SR, 3), "end_s": round(e / SR, 3),
                             "score": round(cosine(ref_emb, emb), 4), "speech_fraction": round(fraction, 3),
                             "quiet": fraction < MIN_SPEECH_FRACTION})
    voiced = [g for g in segments if not g["quiet"]]
    low = min(voiced, key=lambda g: g["score"]) if voiced else None
    return {"index": i, "label": label, "sha256": digest, "duration_s": round(n / SR, 3), "score": whole,
            "min_segment_score": low["score"] if low else None,
            "min_segment_start_s": low["start_s"] if low else None,
            "segments": segments}


def release_scratch():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def main():
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr  # library diagnostics cannot corrupt the JSON-line protocol
    for line in sys.stdin:
        try:
            spec = json.loads(line)
            if spec.get("cmd") != "score":
                raise ValueError("unknown command")
            reply = score(spec)
        except Exception as exc:
            traceback.print_exc()
            reply = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        finally:
            release_scratch()
        protocol.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
