"""Create one instrumental cue with the offline ACE-Step XL Base Diffusers pipeline."""
import hashlib
import json
import os
import sys
import time
import traceback
import wave
from contextlib import contextmanager
from pathlib import Path

MODEL = "acestep-v15-xl-base"
WEIGHTS = Path("/models/audio") / MODEL
REPO = "ACE-Music/acestep-v15-xl-base-diffusers"
REVISION = "8f40447d21ee59ad4dcee6c99ce248027410bfec"
STEPS = 50
SAMPLE_RATE = 48000


class Paused(Exception):
    pass


@contextmanager
def publish(path, durable=True):
    """Publish a whole file, including across process loss during a checkpoint write."""
    temp = path.with_name(path.name + ".tmp")
    try:
        yield temp
        if durable:
            with temp.open("rb") as f:
                os.fsync(f.fileno())
        temp.replace(path)
        if durable:
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


def checkpoint(path, signature, step, tensors):
    from safetensors.torch import save_file

    with publish(path) as temp:
        save_file({name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()},
                  str(temp), metadata={"step": str(step), "signature": signature})


def restore(path, signature):
    from safetensors import safe_open

    if not path.exists():
        return 0, None, None
    with safe_open(str(path), framework="pt", device="cpu") as saved:
        meta = saved.metadata()
        step = int(meta["step"])
        if meta["signature"] != signature or not 1 <= step <= STEPS:
            raise ValueError("music checkpoint does not match this generation")
        return step, saved.get_tensor("latents"), saved.get_tensor("apg_momentum")


def write_wav(path, audio, sample_count):
    import numpy as np

    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] < sample_count:
        raise ValueError(f"expected at least {sample_count} stereo samples, got {audio.shape}")
    audio = audio[:, :sample_count]
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
        raise ValueError("ACE-Step returned non-finite or silent audio")
    pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
    with publish(path) as temp, wave.open(str(temp), "wb") as output:
        output.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm.T.tobytes())


def generate(spec):
    import diffusers
    import torch
    from diffusers import AceStepPipeline

    started = time.monotonic()
    job = Path(spec["job_dir"])
    if (job / "PAUSE").exists():
        return {"state": "paused"}
    if spec["model"] != MODEL or (WEIGHTS / "HF_REVISION").read_text().strip() != f"{REPO}@{REVISION}":
        raise ValueError("music weights must match the pinned ACE-Step XL Base revision")
    settings = {"model": MODEL, "repository": REPO, "revision": REVISION, "task_type": "text2music",
                "prompt": spec["prompt"], "lyrics": "[Instrumental]", "duration": spec["duration"],
                "seed": spec["seed"], "bpm": spec["bpm"], "keyscale": spec["keyscale"],
                "num_inference_steps": STEPS, "guidance_scale": 7.0, "shift": 3.0,
                "dtype": "bfloat16", "diffusers_version": diffusers.__version__,
                "torch_version": torch.__version__, "checkpoint_format": 1}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    saved = job / "ckpt" / "music.safetensors"
    saved.parent.mkdir(exist_ok=True)
    step, latents, momentum = restore(saved, fingerprint)
    pipe = AceStepPipeline.from_pretrained(str(WEIGHTS), torch_dtype=torch.bfloat16,
                                           local_files_only=True, use_safetensors=True).to("cuda")
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    if pipe.sample_rate != SAMPLE_RATE:
        raise ValueError(f"unexpected ACE-Step sample rate {pipe.sample_rate}")

    def on_step_end(pipeline, index, timestep, tensors):
        # The Euler state alone cannot reproduce XL Base: its guidance has a running average.
        completed = index + 1
        checkpoint(saved, fingerprint, completed, tensors)
        with publish(job / "progress.json", durable=False) as temp:
            temp.write_text(json.dumps({"stage": "music", "step": completed, "total": STEPS}))
        if (job / "PAUSE").exists():
            raise Paused()

    try:
        result = pipe(prompt=settings["prompt"], lyrics=settings["lyrics"], audio_duration=settings["duration"],
                      bpm=settings["bpm"], keyscale=settings["keyscale"], num_inference_steps=STEPS,
                      guidance_scale=settings["guidance_scale"], shift=settings["shift"],
                      generator=torch.Generator(device="cuda").manual_seed(settings["seed"]),
                      latents=latents, resume_step=step, resume_apg=momentum,
                      callback_on_step_end=on_step_end, callback_on_step_end_tensor_inputs=["latents", "apg_momentum"],
                      output_type="np")
    except Paused:
        return {"state": "paused"}
    if (job / "PAUSE").exists():
        return {"state": "paused"}
    audio = result.audios[0]
    count = round(SAMPLE_RATE * settings["duration"])
    out = job / "out"
    out.mkdir(exist_ok=True)
    write_wav(out / "music.wav", audio, count)
    receipt = {**settings, "sample_rate": SAMPLE_RATE, "channels": 2, "encoding": "PCM_16",
               "generated_samples_per_channel": audio.shape[1], "saved_samples_per_channel": count,
               "gpu": torch.cuda.get_device_name(), "cuda_version": torch.version.cuda,
               "resumed_from_step": step, "attempt_elapsed_seconds": round(time.monotonic() - started, 3),
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    with publish(out / "receipt.json") as temp:
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
    return {"state": "succeeded", "outputs": [f"{spec['out']}/music.wav", f"{spec['out']}/receipt.json"]}


def main():
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    for line in sys.stdin:
        try:
            spec = json.loads(line)
            if spec.get("cmd") != "generate":
                raise ValueError("unknown music command")
            reply = generate(spec)
        except Exception as exc:
            traceback.print_exc()
            reply = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        print(json.dumps(reply), file=protocol, flush=True)


if __name__ == "__main__":
    main()
