"""One on-demand ACE Music Flash job, using the ComfyUI adapter's JSON-lines protocol."""
import json
import os
import sys
import time
import traceback
from pathlib import Path

from run import MODEL, REPO, REVISION, run


class Paused(Exception):
    """No intermediate tensor checkpoint. Resume by replaying the saved seed."""


def generate(spec):
    if spec.get("cmd") != "generate" or spec.get("model") != MODEL:
        raise ValueError("expected an ACE Music Flash generation request")
    job = Path(spec["job_dir"])
    out = job / "out"
    out.mkdir(exist_ok=True)
    wav, meta = job / "pending.wav", job / "pending.json"
    start = time.monotonic()

    def progress(stage, current, total):
        if (job / "PAUSE").exists():
            raise Paused()
        tmp = job / "progress.tmp"
        tmp.write_text(json.dumps({"stage": stage, "step": current, "total": total}))
        tmp.replace(job / "progress.json")

    try:
        progress("load", 0, 1)
        info = run(spec, wav, progress=progress)
        import torch
        receipt = {"model": MODEL, "repository": REPO, "revision": REVISION,
                   "source_commit": "73ec27d10620fcfb670c9ff6bc588b6a22bfd76e",
                   "prompt": spec["prompt"], "abc_score": spec.get("abc_score"),
                   "requested_duration": spec["duration"], "encoding": "PCM_24",
                   "backend": "transformers", "dtype": "bfloat16", "drafter": False,
                   "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "attempt_elapsed_seconds": round(time.monotonic() - start, 3), **info}
        meta.write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        progress("decoder", 1, 1)
        wav.replace(out / "music.wav")
        meta.replace(out / "receipt.json")
        return {"state": "succeeded", "outputs": [f"{spec['out']}/music.wav", f"{spec['out']}/receipt.json"]}
    except Paused:
        return {"state": "paused"}
    finally:
        wav.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)


if __name__ == "__main__":
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        result = generate(json.loads(sys.stdin.readline()))
    except Exception as exc:
        traceback.print_exc()
        result = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
    print(json.dumps(result), file=protocol, flush=True)
