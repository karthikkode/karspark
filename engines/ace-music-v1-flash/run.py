"""Render one offline instrumental from JSON in the ACE Music V1 Flash worker venv."""

import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

MODEL = "ace-music-v1-flash"
REPO = "ACE-Music/ACE-Music-V1-Flash"
REVISION = "24af681c6be59f85cca8213a898de2e0b854ea04"
SAMPLE_RATE = 48000


def options(request):
    """Pass only generation controls to ACE. An ABC score is inline text, never a path."""
    from acemusic.options import validate_options

    prompt = request["prompt"].strip()
    if not prompt:
        raise ValueError("a music prompt is required")
    if "instrumental" not in prompt.lower():
        prompt = "Instrumental. " + prompt
    # ACE normalizes empty lyrics to [Instrumental] for the LM and zxx for the DiT.
    return validate_options({
        "caption": prompt,
        "lyrics": "",
        "duration": request["duration"],
        "seed": request["seed"],
        "bpm": request.get("bpm"),
        "keyscale": request.get("keyscale"),
        "abc": False,  # validate_options enables ABC when the user supplies a score
        "score": request.get("abc_score"),
        "sampler": "ab3",
        "steps": 15,
        "cfg_scale": 1,
        "streaming": False,
    })


def compose(weights, settings, progress):
    """Use the released planner and token sampler, retaining only the final checkpoint."""
    from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM
    from acemusic.lm.contract import code_generation_budget

    total = code_generation_budget(settings["duration"])
    state = None

    def emit(event, **data):
        nonlocal state
        if event == "checkpoint":
            state = data["state"]
        elif event == "lm_progress" and progress:
            stage = data["stage"]
            progress(stage, data["tokens"], total if stage == "music" else 1024)

    # The portable BF16 backend does both learned loop visits without speculative drafting.
    lm = AceMusicFlashTransformersLM(weights / "lm", device="cuda", dtype="bfloat16")
    try:
        result = lm.run({"options": settings, "cancel": "offline"}, emit)
    finally:
        lm.close()
    if result["status"] != "complete" or not state or not state.get("music_tokens"):
        raise RuntimeError("ACE Music did not finish composing")
    return state["music_tokens"], state["condition"]


def run(request: dict, output_path: str | Path, *, progress=None) -> dict:
    """Render in the worker process. progress(stage, current, total) may raise to stop."""
    weights = Path(os.environ.get("ACE_MODEL_DIR", "/model"))
    if (weights / "HF_REVISION").read_text().strip() != f"{REPO}@{REVISION}":
        raise ValueError("ACE Music V1 Flash requires the pinned model revision")

    os.environ.update(HF_HUB_OFFLINE="1", ACEMUSIC_LOOP_DEPTH="2", ACEMUSIC_ENCODER_BITS="0",
                      ACEMUSIC_COMPILE="0", ACEMUSIC_DECODER_HALF="0")
    settings = options(request)
    import numpy as np
    import torch
    from acemusic.audio_output import write_wav
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("ACE Music V1 Flash needs a CUDA device with BF16 support")
    seed = settings["seed"]
    torch.manual_seed(seed)
    device = torch.device("cuda")
    with torch.inference_mode():
        tokens, condition = compose(weights, settings, progress)
        if progress:
            progress("dit", 0, settings["steps"])
        # Render one continuous sequence, with neither streaming windows nor crossfades.
        dit = AceMusicFlashDiT(weights / "dit", device=device)
        latent, _ = dit.generate(tokens, condition, torch.empty((0, 128), device=device),
                                 seed=seed, sampler=settings["sampler"], steps=settings["steps"],
                                 scale=settings["cfg_scale"], full_context=True)
        del dit
        if progress:
            progress("decoder", 0, 1)
        decoder = AceMusicFlashAudioDecoder(weights / "decoder", device=device)
        audio = decoder.decode(latent).float().cpu().numpy()

    if audio.shape != (len(tokens) * (SAMPLE_RATE // 25), 2):
        raise RuntimeError(f"unexpected ACE Music stereo waveform shape {audio.shape}")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
        raise RuntimeError("ACE Music returned invalid or silent audio")
    # Upstream's 24-bit listening export uses a single loudness gain and oversampled soft clipping.
    gain = write_wav(audio, output_path)
    return {"samples": len(audio), "duration": len(audio) / SAMPLE_RATE, "sample_rate": SAMPLE_RATE,
            "channels": 2, "seed": seed, "bpm": condition.get("bpm"), "keyscale": condition.get("keyscale"),
            "music_tokens": len(tokens), "wav_gain": gain, "steps": settings["steps"], "sampler": settings["sampler"]}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: /ace/venv/bin/python /ace/run.py REQUEST.json OUTPUT.wav")
    with redirect_stdout(sys.stderr):
        result = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), sys.argv[2])
    print(json.dumps(result, allow_nan=False))
