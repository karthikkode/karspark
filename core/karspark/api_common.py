"""Shared pieces of the HTTP API: auth, errors, request-log detail and the public job shape."""
from __future__ import annotations

import importlib.util
import ipaddress
import math
import os
import random
import sys
from pathlib import Path
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from .jobs import JobError
from .keys import Principal, bearer

INPUTS = {  # job kind -> input name -> (media type, list?)
    "image": {"reference_images": ("image", True)},
    "layers": {"image": ("image", False)},
    "video": {"first_frame": ("image", False), "last_frame": ("image", False)},
    "talking_video": {"image": ("image", False), "last_frame": ("image", False), "video": ("video", False),
                      "audio": ("audio", False)},
    "upscale_image": {"image": ("image", False)},
    "upscale_video": {"video": ("video", False)},
    "studio_video": {"video": ("video", False), "background": ("image", False)},
    "speech": {"voice": ("audio", False)},
    "music": {},
    "transcription": {"audio": ("audio", False)},
    "voice_lora": {"manifest": ("application", False), "clips": ("audio", True)},
    "speaker_similarity": {"reference": ("audio", False), "takes": ("audio", True)},
    "remove_background": {"image": ("image", False)},
    "depth": {"image": ("image", False)},
    "inpaint": {"image": ("image", False), "mask": ("image", False)},
    "text": {"images": ("image", True)},
}


def err(status, message, type_="invalid_request_error", **extra):
    return JSONResponse({"error": {"message": message, "type": type_, **extra}}, status_code=status)


def log_info(request: Request) -> dict:
    return request.scope.setdefault("state", {}).setdefault("log", {})


async def principal(request: Request) -> Principal:
    """FastAPI dependency: the caller's key -> Principal (401), then its rate limit (429)."""
    app = request.app.state.k
    p = await app.keys.verify(bearer(request.headers))
    if not p:
        raise HTTPException(401, "missing or invalid API key")
    info = log_info(request)
    info.update(key_id=p.key_id, project=p.name, tier=p.tier.name)
    wait = app.ratelimit.check_request(p)
    if wait:
        app.log.scheduler_event("rate_limited", project=p.name, wait_s=round(wait, 1))
        raise HTTPException(429, f"rate limit for tier {p.tier.name}; retry in {wait:.0f}s",
                            headers={"Retry-After": str(int(wait) + 1)})
    return p


def job_view(j: dict, eta=None, scheduling=None) -> dict:
    out = {k: j.get(k) for k in ("id", "kind", "model", "state", "priority", "priority_req", "project", "created",
                                 "started", "finished", "artifacts_expired_at", "run_s", "progress", "outputs", "error", "preemptions",
                                 "paused_by", "attempts")}
    out["object"] = "job"
    out["params"] = j.get("params")
    if out["progress"] and "partial" in out["progress"]:  # text jobs: don't ship the whole partial on every poll
        p = dict(out["progress"])
        p["partial_chars"] = len(p.pop("partial") or "")
        p["reasoning_chars"] = len(p.pop("reasoning", None) or "")   # thinking models reason before answering
        out["progress"] = p
    out.update(eta_s=eta, waiting_for=None, required_mode=None, engine=None, family=None)
    if scheduling:
        out.update({k: scheduling.get(k) for k in ("eta_s", "waiting_for", "required_mode", "engine", "family")})
    if j["state"] == "paused":
        out["waiting_for"] = {"code": "user", "message": "waiting for resume"}
    return out


def check_webhook(url):
    if url is None:
        return None
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise JobError("webhook must be an http(s) URL")
    try:
        ip = ipaddress.ip_address(u.hostname)
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified:
            raise JobError("webhook can't point at this machine")
    except ValueError:
        if u.hostname in ("localhost",) or u.hostname.endswith(".localhost"):
            raise JobError("webhook can't point at this machine")
    return url


_wf = None


def workflows():
    """The adapter's workflows.py (pure Python), used to validate media params at submit time, so a bad
    request is a 400 now instead of a failed job later. Bundled into the core image; the repo in tests."""
    global _wf
    if _wf is None:
        candidates = [os.environ.get("KARSPARK_WORKFLOWS", ""), str(Path(__file__).parent / "_workflows.py"),
                      str(Path(__file__).resolve().parents[2] / "engines/comfyui/adapter/workflows.py")]
        path = next(p for p in candidates if p and Path(p).is_file())
        spec = importlib.util.spec_from_file_location("karspark_workflows", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["karspark_workflows"] = mod
        spec.loader.exec_module(mod)
        _wf = mod
    return _wf


def default_model(kind):
    return workflows().MODELS[kind][0]


def validate_media(kind, params, inputs):
    """Builds the graph with dummy file names; WorkflowError -> 400."""
    if kind == "speech" and params.get("model") == "fish-drama-3":
        text = params.get("text")
        voice_text = params.get("voice_text")
        if not isinstance(text, str) or not text.strip() or len(text) > 700:
            raise JobError("Fish Drama 3 requires 1–700 characters of text per job")
        description = params.get("voice_description")
        if params.get("voice") is not None:      # a built-in IndexTTS name; Fish has none
            raise JobError("Fish Drama 3 has no built-in voices: upload a reference voice, or omit voice "
                           "and describe one in voice_description")
        if inputs.get("voice"):
            if not isinstance(voice_text, str) or not voice_text.strip() or len(voice_text) > 4000:
                raise JobError("Fish Drama 3 requires the reference voice's exact transcript in voice_text")
            if description is not None:
                raise JobError("voice_description applies only without a reference voice")
        else:
            if voice_text is not None:
                raise JobError("voice_text requires a reference voice file")
            if description is not None and (not isinstance(description, str) or not description.strip()
                                            or len(" ".join(description.split())) > 500 or "<|" in description):
                raise JobError("Fish voice_description must be 1–500 characters without <| tokens")
        if not isinstance(params.get("seed"), int) or not 0 <= params["seed"] < 2**32:
            raise JobError("Fish Drama 3 seed must be an unsigned 32-bit integer")
        for name in ("temperature", "top_p", "epsilon_cutoff"):
            value = params.get(name)
            if value is not None:
                low = 0 if name == "epsilon_cutoff" else .1
                if (type(value) not in (int, float) or not math.isfinite(value) or value < low or value > 1
                        or (name == "epsilon_cutoff" and value == 1)):
                    raise JobError(f"Fish {name} must be {low}..1" + (" (exclusive of 1)" if name == "epsilon_cutoff" else ""))
        if params.get("top_k") is not None and (type(params["top_k"]) is not int or params["top_k"] < 0):
            raise JobError("Fish top_k must be a nonnegative integer")
        if params.get("fp32_encoder") is not None and type(params["fp32_encoder"]) is not bool:
            raise JobError("Fish fp32_encoder must be boolean")
        return
    wf = workflows()
    if kind == "voice_lora":
        # Exercise the worker's real job-local path checks with the staged filenames.
        dummy = {k: ([f"x/in/{x}" for x in v] if isinstance(v, list) else f"x/in/{v}") for k, v in inputs.items()}
    else:
        dummy = {k: ([f"x{i}.png" for i, _ in enumerate(v)] if isinstance(v, list) else "x.png") for k, v in inputs.items()}
    try:
        wf.build(kind, params, dummy, {"job_dir": "/jobs/x", "run_id": "v", "out": "x/out"})
    except wf.WorkflowError as e:
        raise JobError(str(e))


def new_seed():
    return random.randint(0, 2**31 - 1)
