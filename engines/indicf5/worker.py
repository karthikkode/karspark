"""One owner job per process. No network, user code, pickle or caller-selected file paths."""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import traceback
import wave

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import Backend, REVISION

STORE = Path("/adapters")
JOBS = Path("/jobs")
PASSES = 10
LISTEN = (1, 3, 5, 10)
JOB_ID = re.compile(r"job_[0-9a-f]{16}")
MODEL = "indicf5-lora"
FORMAT = "indicf5-r32-v1"


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Paused(Exception):
    pass


def check(job):
    if (job / "PAUSE").exists():
        raise Paused()


@contextlib.contextmanager
def atomic(path, durable=True):
    fd, name = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        if durable:
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
        tmp.replace(path)
        if durable:
            fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj, durable=True):
    with atomic(path, durable) as tmp:
        tmp.write_text(json.dumps(obj, allow_nan=False))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest(spec, job):
    require(JOB_ID.fullmatch(job.name) and job.parent == JOBS and not job.is_symlink(), "Bad job")
    require(spec["model"] in (MODEL, "indic-speak-lora", "svara-tts-v1-lora") and type(spec["seed"]) is int and 0 <= spec["seed"] < 2**31, "Bad seed or model")
    path = Path(spec["manifest"])
    require(path.parent == job / "in" and not path.is_symlink() and path.stat().st_size <= 4 << 20, "Bad manifest")
    raw = path.read_bytes()
    plan = json.loads(raw)
    train = plan["action"] == "train"
    require(train or plan["action"] == "audition", "Unknown action")
    expected = {"probes"} if train else {"adapter_job", "epoch", "targets"}
    if spec["model"] != MODEL and "experiment" in plan:
        require(plan["experiment"] in ("attention32", "expanded64"), "Unknown speech experiment")
        expected.add("experiment")
    if not train and spec["model"] == "indic-speak-lora" and "strength" in plan:
        require(type(plan["strength"]) in (int, float) and 0 <= plan["strength"] <= 1.25, "Invalid LoRA strength")
        expected.add("strength")
    if not train and spec["model"] != MODEL and "profiles" in plan:
        expected.add("profiles")
    require(set(plan) == {"action", "clips", "reference"} | expected, "Unexpected manifest fields")
    clips = plan["clips"]
    require(isinstance(clips, list) and 1 <= len(clips) == len(spec["clips"]) <= 5000, "Clip count mismatch")
    require(type(plan["reference"]) is int and 0 <= plan["reference"] < len(clips), "Bad reference index")
    if not train:
        require(len(clips) == 1 and JOB_ID.fullmatch(plan["adapter_job"]) and
                type(plan["epoch"]) is int and 1 <= plan["epoch"] <= PASSES, "Invalid audition")
    targets = plan["probes" if train else "targets"]
    require(isinstance(targets, list) and 1 <= len(targets) <= (8 if train else 200), "Bad reading count")
    seen = set()
    for r in clips + targets:
        require(isinstance(r["id"], str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", r["id"]) and
                r["id"] not in seen, "Invalid or repeated id")
        seen.add(r["id"])
        require(isinstance(r["text"], str) and 1 <= len(r["text"]) <= 400 and
                r["text"] == r["text"].strip() and r["text"].isprintable(), "Invalid text")
    for r in clips:
        require(set(r) == {"id", "text", "frames", "sha256"} and type(r["frames"]) is int
                and 24000 <= r["frames"] <= 360000 and len(r["text"]) <= r["frames"] // 256
                and re.fullmatch(r"[0-9a-f]{64}", r["sha256"]), "Invalid clip metadata")
    require(len({r["sha256"] for r in clips}) == len(clips), "Repeated WAV")
    require(sum(r["frames"] for r in clips) <= 24000 * 3600 * 8, "Audio exceeds eight hours")
    for r in targets:
        require(set(r) == {"id", "text"}, "Invalid reading metadata")
    return plan, targets, sha(raw)


def pcm(path, job, row):
    path = Path(path)
    require(path.parent == job / "in" and not path.is_symlink() and path.stat().st_size <= 1 << 20, "Bad WAV input")
    raw = path.read_bytes()
    require(sha(raw) == row["sha256"], "Wrong WAV hash or clip order")
    with wave.open(io.BytesIO(raw), "rb") as w:
        require((w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()) ==
                (1, 24000, 2, row["frames"]), "WAV format or duration mismatch")
        samples = w.readframes(w.getnframes())
    require(len(samples) == 2 * row["frames"], "Short WAV")
    return torch.frombuffer(bytearray(samples), dtype=torch.int16).float().div_(32768)


def batches(rows):
    """Pad to each batch's longest item. Shuffle whole batches separately for each pass."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["frames"])
    batch = []
    for i in order:
        frames = 1 + rows[i]["frames"] // 256
        if len(batch) == 24 or frames * (len(batch) + 1) > 9600:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def learning_rate(step, steps):
    warm = max(1, steps // 10)
    return 1e-4 * min(step / warm, (steps - step + 1) / (steps - warm + 1))


def store(path, params, meta, opt=None):
    tensors = {key: p.detach().cpu() for key, p in params.items()}
    if opt is not None:
        for name, param in params.items():
            for field in ("step", "exp_avg", "exp_avg_sq"):
                tensors[field + "/" + name] = opt.state[param][field].detach().cpu()
    with atomic(path) as tmp:
        save_file(tensors, str(tmp), metadata={"state": json.dumps(meta, allow_nan=False)})


@torch.no_grad()
def restore(path, params, identity, opt=None):
    require(not path.is_symlink() and not path.parent.is_symlink(), "Invalid adapter path")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        state = json.loads(f.metadata()["state"])
        require(all(state.get(k) == v for k, v in identity.items()), "Checkpoint identity mismatch")
        require(len(f.keys()) == len(params) * (4 if opt is not None else 1), "Wrong tensor count")
        for name, p in params.items():
            data = f.get_tensor(name)
            require(data.shape == p.shape and data.dtype == p.dtype and torch.isfinite(data).all(), "Invalid adapter")
            p.copy_(data)
            if opt is not None:
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    v = f.get_tensor(key + "/" + name)
                    require(v.shape == (() if key == "step" else p.shape) and torch.isfinite(v).all(), "Invalid Adam state")
                    opt.state[p][key] = v.clone() if key == "step" else v.to(p.device, copy=True)
    return state


def wav(path, data):
    require(data.ndim == 1 and 0 < len(data) <= 4096 * 256 and torch.isfinite(data).all()
            and data.abs().max() > 1e-5, "Empty or invalid synthesis")
    pcm16 = (data / max(1., data.abs().max().item()) * 32767).round().short().numpy().astype("<i2")
    with atomic(path) as tmp:
        with wave.open(str(tmp), "wb") as w:
            w.setparams((1, 2, 24000, len(data), "NONE", "not compressed"))
            w.writeframes(pcm16.tobytes())


def progress(job, stage, step, steps, **values):
    save_json(job / "progress.json", dict(stage=stage, step=step, steps=steps, **values), durable=False)


def readings(job, model, ref, seed, targets, label, outputs):
    model.set_enabled(label != "base")
    for i, r in enumerate(targets):
        check(job)
        name = f"{label}-{r['id']}.wav"
        path = job / "out" / name
        if not path.exists():
            progress(job, "reading-" + label, i, len(targets))
            wav(path, model.synthesize(*ref, r["text"], seed + i))
        outputs.append(name)
    model.set_enabled(True)


def parity(job, model, ref, text, seed, folder, identity):
    """Compare all three paths at identical sampling settings before any update."""
    params = model.adapters()
    initial = folder / "initial.safetensors"
    store(initial, params, identity)
    try:
        model.set_enabled(False)
        model.synthesize(*ref, text, seed)  # warm up the first CUDA kernels before the parity check
        check(job)
        gold = model.synthesize(*ref, text, seed)
        model.set_enabled(True)
        for reload in (False, True):
            check(job)
            if reload:
                restore(initial, params, identity)
            test = model.synthesize(*ref, text, seed)
            require(gold.shape == test.shape and torch.allclose(gold, test, atol=2e-5, rtol=1e-4),
                    "Zero adapter or reload failed parity")
        return gold
    finally:
        initial.unlink(missing_ok=True)


def train(job, model, spec, plan, targets, ref, folder, identity, outputs):
    seed = spec["seed"]
    rows = plan["clips"]
    groups = list(batches(rows))
    total = len(groups) * PASSES
    params = model.adapters()
    opt = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=.01, foreach=True)
    latest = folder / "resume.safetensors"
    if latest.is_file():
        state = restore(latest, params, identity, opt)
    else:
        progress(job, "zero-adapter-check", 0, total)
        gold = parity(job, model, ref, targets[0]["text"], seed, folder, identity)
        wav(job / "out" / ("base-" + targets[0]["id"] + ".wav"), gold)
        state = dict(identity, step=0, training_s=0., warm_s=0., epoch_stats=[], sum_loss=0.)
    readings(job, model, ref, seed, targets, "base", outputs)
    mels = []
    if state["step"] < total:
        for i, (path, row) in enumerate(zip(spec["clips"], rows, strict=True)):
            check(job)
            if i % 100 == 0:
                progress(job, "preparing-mels", i, len(rows))
            m = model.mel(pcm(path, job, row))
            require(m.shape == (row["frames"] // 256 + 1, 100) and torch.isfinite(m).all(), "Bad mel")
            mels.append(m)
    for epoch in range(1, PASSES + 1):
        order = groups.copy()
        random.Random(seed + epoch).shuffle(order)
        for j, indices in enumerate(order):
            step = (epoch - 1) * len(groups) + j + 1
            if step <= state["step"]:
                continue
            if (job / "PAUSE").exists():
                if state["step"]:
                    store(latest, params, state, opt)
                raise Paused()
            start = time.monotonic()
            # Random masks, Python dropout decisions and Torch noise depend on the logical
            # update only, independent of the number of prior probes and thermal pauses.
            random.seed(seed + step)
            torch.manual_seed(seed + step)
            opt.param_groups[0]["lr"] = lr = learning_rate(step, total)
            opt.zero_grad(set_to_none=True)
            loss = model.loss([mels[i] for i in indices], [rows[i]["text"] for i in indices])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            loss_value = loss.item()
            require(math.isfinite(loss_value) and (step != 1 or norm.item() > 0), "Invalid update")
            opt.step()
            if model.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            state["step"] = step
            state["training_s"] += elapsed
            state["sum_loss"] += loss_value
            if step <= 10:
                state["warm_s"] += elapsed
            speed = ((state["training_s"] - state["warm_s"]) / (step - 10) if step > 10
                     else state["training_s"] / step)
            if step == 50:
                state["s_per_step_11_50"] = speed
            if j == len(groups) - 1:
                state["epoch_stats"].append(dict(epoch=epoch, step=step, training_s=state["training_s"],
                                                mean_loss=state["sum_loss"]/len(groups)))
                state["sum_loss"] = 0.
                store(folder / f"e{epoch:02d}.safetensors", params, dict(identity, epoch=epoch, step=step))
            if step % 50 == 0 or j == len(groups) - 1 or (job / "PAUSE").exists():
                store(latest, params, state, opt)
            progress(job, "training", step, total, epoch=epoch, loss=round(loss_value, 6),
                     lr=lr, seconds_per_step=round(speed, 4), expected_compute_s=round(speed * (total - step)),
                     timing_11_50=state.get("s_per_step_11_50"), peak_gib=peak())
        if epoch in LISTEN:
            # A resumed later epoch already has all earlier probes. Never relabel a later
            # adapter as an earlier one, even if a prior output is unexpectedly missing.
            label = f"e{epoch:02d}"
            if state["step"] > epoch * len(groups):
                for target in targets:
                    name = label + "-" + target["id"] + ".wav"
                    require((job / "out" / name).is_file(), "Missing completed probe")
                    outputs.append(name)
            else:
                restore(folder / (label + ".safetensors"), params, dict(identity, epoch=epoch))
                readings(job, model, ref, seed, targets, label, outputs)
    return dict(steps=total, epoch=PASSES, steps_per_pass=len(groups), epoch_stats=state["epoch_stats"],
                training_s=state["training_s"], seconds_per_step_11_50=state.get("s_per_step_11_50"),
                zero_adapter_parity=True, trainable=sum(p.numel() for p in params.values()))


def peak():
    return round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else 0


def run(spec, backend=Backend):
    job = Path(spec["job_dir"])
    plan, targets, fingerprint = read_manifest(spec, job)
    seed = spec["seed"]
    action = plan["action"]
    train_id = job.name if action == "train" else plan["adapter_job"]
    folder = STORE / train_id
    require(not folder.is_symlink(), "Invalid adapter directory")
    check(job)
    progress(job, "loading", 0, 1)
    random.seed(seed)
    torch.manual_seed(seed)
    model = backend()
    for row in plan["clips"] + targets:
        model.check_text(row["text"])
    idx = plan["reference"]
    row = plan["clips"][idx]
    ref = (pcm(spec["clips"][idx], job, row), row["text"])
    outputs = []
    identity = dict(format=FORMAT, base=REVISION, adapter_job=train_id, seed=seed)
    if action == "train":
        folder.mkdir(mode=0o700, exist_ok=True)
        extra = train(job, model, spec, plan, targets, ref, folder,
                      dict(identity, manifest_sha256=fingerprint), outputs)
    else:
        epoch = plan["epoch"]
        completed = json.loads((folder / "complete.json").read_bytes())
        require(all(completed.get(k) == v for k, v in identity.items()), "Training job mismatch")
        state = restore(folder / f"e{epoch:02d}.safetensors", model.adapters(), dict(completed, epoch=epoch))
        extra = dict(epoch=epoch, steps=state["step"])
        for label in ("base", f"e{epoch:02d}"):
            readings(job, model, ref, seed, targets, label, outputs)
    save_json(job / "out" / "report.json",
              dict(identity, **extra, model=MODEL, action=action, clips=len(plan["clips"]), outputs=outputs,
                   manifest_sha256=fingerprint, peak_gib=peak()))
    if action == "train":
        save_json(folder / "complete.json", dict(identity, manifest_sha256=fingerprint))
    progress(job, "complete", extra["steps"], extra["steps"], epoch=extra["epoch"])
    return {"state": "succeeded", "outputs": [f"{job.name}/out/{name}" for name in ["report.json", *outputs]]}


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    with contextlib.redirect_stdout(sys.stderr):
        try:
            spec = json.loads(sys.stdin.readline())
            if spec['model'] == MODEL:
                result = run(spec)
            else:
                sys.modules['worker'] = sys.modules[__name__]
                import discrete
                result = discrete.run(spec)
        except Paused:
            result = {"state": "paused"}
        except Exception as exc:
            traceback.print_exc()
            result = {"state": "failed", "error": {"message": f"Voice adapter: {type(exc).__name__}: {str(exc)[:300]}"}}
    print(json.dumps(result), flush=True)
