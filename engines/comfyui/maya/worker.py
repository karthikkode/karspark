#!/usr/bin/env python3
"""Offline Maya 2 Native voice cloning over the adapter's JSON-lines worker protocol."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import wave


SR = 24_000
MAX_REFERENCE_SECONDS = 30
MODEL_REVISION = "76aedafc325fb72413569a0e15121d58ea2ac312"
MODEL_ROOT = Path("/models/audio")
SAMPLING_FIELDS = ("seed", "temperature", "top_p", "top_k")


class PauseRequested(Exception):
    pass


def check_pause(job_dir):
    if (job_dir / "PAUSE").exists():
        raise PauseRequested()


def publish(temp, path):
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    temp.replace(path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def manifest_identity(reference, options):
    import soundfile

    try:
        info = soundfile.info(reference)
    except soundfile.LibsndfileError as exc:
        raise ValueError("invalid reference audio") from exc
    if not 0 < info.frames <= MAX_REFERENCE_SECONDS * info.samplerate:
        raise ValueError(f"Maya needs a nonempty reference of at most {MAX_REFERENCE_SECONDS} seconds")
    with reference.open("rb") as stream:
        reference_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = json.dumps({"reference_sha256": reference_sha256, **options}, ensure_ascii=False, sort_keys=True)
    return {"schema": 1, "model": MODEL_REVISION, "input_sha256": hashlib.sha256(metadata.encode()).hexdigest()}


def load_model(job_dir):
    # Maya's CUDA context must fit alongside Fish and whichever ComfyUI models were evicted.
    deadline = time.monotonic() + 60
    while True:
        check_pause(job_dir)
        available_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
        if available_kib >= 16 * 1024**2:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Maya requires 16 GiB of available memory before activation")
        time.sleep(0.2)

    from maya3 import Maya3TTS, hub

    paths = hub.resolve(MODEL_ROOT / "maya2-native", mimi=MODEL_ROOT / "mimi",
                        ecapa=MODEL_ROOT / "ecapa-voxceleb", local_files_only=True)
    return Maya3TTS.from_pretrained(paths["ckpt"], backbone_dir=paths["backbone_dir"],
                                   mimi_dir=paths["mimi_dir"], ecapa_dir=paths["ecapa_dir"],
                                   voices=False, max_seats=1)


def render(job_dir, reference, options, wav):
    tts = load_model(job_dir)
    try:
        check_pause(job_dir)
        voice = tts.register_voice("reference", ref_audio=reference, ref_text=options["voice_text"],
                                   lang=options["voice_lang"], mode="icl_spk")
        check_pause(job_dir)
        info = {}
        sampling = {name: options[name] for name in SAMPLING_FIELDS if options[name] is not None}
        with closing(tts.stream(options["text"], lang=options["lang"], voice=voice,
                                normalize=True, info=info, **sampling)) as chunks:
            for chunk in chunks:
                wav.writeframesraw(chunk.astype("<i2", copy=False).tobytes())
        stops = [piece["reason"] for piece in info.get("stops", [])]
        if not stops or any(not reason.startswith("aeos") for reason in stops):
            raise ValueError(f"Maya did not finish reading the script ({', '.join(stops) or 'no audio'})")
    finally:
        tts.close()


def synth(spec):
    job_dir = Path(spec["job_dir"])
    check_pause(job_dir)
    reference = Path(spec["voice"])
    if reference.parent != job_dir / "in":
        raise ValueError("Maya requires an uploaded reference voice")

    options = {"text": spec["text"], "voice_text": spec["voice_text"],
               "lang": spec.get("lang") or "hi", "voice_lang": spec.get("voice_lang") or "hi",
               **{name: spec.get(name) for name in SAMPLING_FIELDS}}
    if not options["voice_text"].strip():
        raise ValueError("Maya requires the reference voice's exact transcript")
    ckpt = job_dir / "ckpt" / "maya"
    ckpt.mkdir(parents=True, exist_ok=True)
    manifest = ckpt / "manifest.json"
    identity = manifest_identity(reference, options)
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Maya checkpoint does not match this job's reference, script or settings")
    else:
        temp_manifest = manifest.with_suffix(".tmp")
        temp_manifest.write_text(json.dumps(identity), encoding="utf-8")
        publish(temp_manifest, manifest)

    completed = ckpt / "speech.wav"
    if not completed.exists():
        # A whole narration is produced in one request. If pause arrives during synthesis, preserve
        # the finished take for resume and exit without registering an output.
        check_pause(job_dir)
        temp = ckpt / "speech.tmp"
        try:
            with wave.open(str(temp), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SR)
                render(job_dir, reference, options, wav)
                if not wav.getnframes():
                    raise ValueError("Maya produced no audio")
            publish(temp, completed)
        finally:
            temp.unlink(missing_ok=True)

    check_pause(job_dir)
    with wave.open(str(completed), "rb") as wav:
        duration = wav.getnframes() / SR
    output = job_dir / "out" / "speech.wav"
    output.parent.mkdir(exist_ok=True)
    if not output.exists() or not output.samefile(completed):
        temp_output = output.with_suffix(".tmp")
        temp_output.unlink(missing_ok=True)
        try:
            os.link(completed, temp_output)
            publish(temp_output, output)
        finally:
            temp_output.unlink(missing_ok=True)
    return {"state": "succeeded", "outputs": [f'{spec["out"]}/speech.wav'], "duration_s": round(duration, 2)}


def main():
    with os.fdopen(os.dup(1), "w", buffering=1) as protocol:
        os.dup2(2, 1)  # reserve the original stdout for JSON; route library logs to stderr
        sys.stdout = sys.stderr
        for line in sys.stdin:
            try:
                spec = json.loads(line)
                if spec.get("cmd") != "synth":
                    raise ValueError("unknown command")
                result = synth(spec)
            except PauseRequested:
                result = {"state": "paused"}
            except Exception as exc:
                traceback.print_exc()
                result = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
            protocol.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
