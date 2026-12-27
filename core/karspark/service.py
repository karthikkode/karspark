"""The operations every front door shares (HTTP API, MCP tools, dashboard): submit and control jobs,
status, queue, models, usage. Ownership and tier rules are enforced here, once."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from pathlib import Path

import httpx

from .api_common import INPUTS, check_webhook, default_model, job_view, new_seed, validate_media, workflows
from .files import sniff
from .jobs import FINAL, JobError, new_id

CONTROL = {"type", "kind", "priority", "webhook", "idempotency_key", "wait"}


def parse_priority(v):
    if v is None or v == "":
        return None
    if isinstance(v, str) and v.upper().startswith("P"):
        v = v[1:]
    try:
        p = int(v)
    except (TypeError, ValueError):
        raise JobError("priority must be 0..3 (or P0..P3)")
    if not 0 <= p <= 3:
        raise JobError("priority must be 0..3 (or P0..P3)")
    return p


def _check_voice_access(p, body):
    """Check before idempotent replay, including the shared HTTP/MCP batch path."""
    kind = body.get("type") or body.get("kind")
    if kind == "voice_lora" or body.get("model") in ("indicf5-lora", "indic-speak-lora", "svara-tts-v1-lora"):
        if not p.is_owner:
            raise JobError("voice_lora requires an owner key", 403)
        if kind != "voice_lora":
            raise JobError("This adapter is reserved for voice_lora jobs")


class Service:
    def __init__(self, k):
        self.submit_lock = asyncio.Lock()
        self.k = k  # the app context (karspark.app.Karspark)

    # ---------------------------------------------------------------- jobs
    async def submit(self, p, body: dict, request_id=None, idem_key=None) -> tuple[dict, bool]:
        async with self.submit_lock:
            _check_voice_access(p, body)
            key = idem_key or body.get("idempotency_key")
            old = await self.k.jobs.by_idem(p, key)
            if old:
                return old, False
            if await self.k.jobs.count_open(p.key_id) >= p.tier.max_queued:
                raise JobError(f"too many open jobs for tier {p.tier.name} ({p.tier.max_queued})", 429)
            row = await self._prepare(p, body, request_id, key)
            try:
                await self.k.jobs.publish([row])
            except BaseException:
                self.k.jobs.discard_unpublished(row["id"])
                raise
            self.k.sched.poke()
            return await self.k.jobs.get(row["id"]), True

    async def submit_batch(self, p, items, request_id=None, idem_key=None):
        k = self.k
        if idem_key is not None and (not isinstance(idem_key, str) or not 1 <= len(idem_key) <= 256):
            raise JobError("batch idempotency_key must be a string of 1..256 characters")
        if not isinstance(items, list) or not 1 <= len(items) <= k.cfg.sched.batch_max_items:
            raise JobError(f"jobs must contain 1..{k.cfg.sched.batch_max_items} items")
        for index, item in enumerate(items):
            if isinstance(item, dict):
                try:
                    _check_voice_access(p, item)
                except JobError as exc:
                    raise JobError(f"jobs[{index}]: {exc}", exc.status) from exc
        digest = hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        manifest_key = "batch:" + p.key_id + ":" + hashlib.sha256(idem_key.encode()).hexdigest() if idem_key else None
        async with self.submit_lock:
            old = await k.db.kv_get(manifest_key) if manifest_key else None
            if old:
                if old["hash"] != digest:
                    raise JobError("batch idempotency key already used for a different payload", 409)
                return await self._batch_views(p, old["ids"]), False
            rows, ids, seen = [], [], set()
            try:
                for index, body in enumerate(items):
                    try:
                        if not isinstance(body, dict):
                            raise JobError("each job must be an object")
                        key = body.get("idempotency_key")
                        if key is not None and (not isinstance(key, str) or not key):
                            raise JobError("idempotency_key must be a nonempty string")
                        if key and key in seen:
                            raise JobError("duplicate per-item idempotency_key")
                        if key:
                            seen.add(key)
                        existing = await k.jobs.by_idem(p, key)
                        if existing:
                            ids.append(existing["id"])
                        else:
                            row = await self._prepare(p, body, request_id, key)
                            rows.append(row)
                            ids.append(row["id"])
                    except JobError as exc:
                        raise JobError(f"jobs[{index}]: {exc}", exc.status) from exc
                if await k.jobs.count_open(p.key_id) + len(rows) > p.tier.max_queued:
                    raise JobError(f"batch exceeds open-job limit {p.tier.max_queued}", 429)
                manifest = (manifest_key, {"hash": digest, "ids": ids}) if manifest_key else None
                await k.jobs.publish(rows, manifest)
            except BaseException:
                for row in rows:
                    k.jobs.discard_unpublished(row["id"])
                raise
            k.sched.poke()
            return await self._batch_views(p, ids), True

    async def _batch_views(self, p, ids):
        # Compute the shared queue once for the entire response, rather than once per batch member.
        rows = await self.k.db.all(f"SELECT * FROM jobs WHERE id IN ({','.join('?' for _ in ids)})", ids)
        by_id = {j["id"]: j for j in rows if p.is_owner or j["key_id"] == p.key_id}
        if any(jid not in by_id for jid in ids):
            raise JobError("batch job is no longer available", 404)
        schedule = {r.get("job_id"): r for r in await self.k.sched.queue_view()} if any(
            j["state"] == "queued" for j in rows) else {}
        return [job_view(by_id[jid], scheduling=schedule.get(jid)) for jid in ids]

    async def _prepare(self, p, body: dict, request_id=None, idem_key=None):
        k = self.k
        kind = body.get("type") or body.get("kind")
        if kind not in INPUTS:
            raise JobError(f"type must be one of: {', '.join(INPUTS)}")
        if kind == "transcription" and not k.cfg.transcription_validated and not p.is_owner:
            raise JobError("transcription is in owner validation; accuracy has not been approved for downstream use", 503)
        idem_key = idem_key or body.get("idempotency_key")
        priority = parse_priority(body.get("priority"))
        webhook = check_webhook(body.get("webhook"))
        params = {key: v for key, v in body.items() if key not in CONTROL and key not in INPUTS[kind]}
        if kind == "text":
            model, _coding = k.sched.resolve_text_model(p, body.get("model") or "text")
            if not (params.get("prompt") or params.get("messages")):
                raise JobError("prompt or messages is required")
            if params.get("json_schema") is not None:
                response_format(params["json_schema"])          # 400 now rather than a failed job later
        else:
            model = body.get("model") or default_model(kind)
            if model not in k.cfg.capability_models(kind) or not k.cfg.mode_of_model(model):
                raise JobError(f"model {model!r} can't do {kind}; use one of: {', '.join(k.cfg.capability_models(kind))}")
        params["model"] = model
        voice = body.get("voice")
        if kind == "speech" and isinstance(voice, str) and voice in workflows().VOICES:
            # IndexTTS accepts its built-in voice names. Fish validation rejects them explicitly.
            params["voice"], body = voice, {**body, "voice": None}
        if kind == "music":
            params.setdefault("duration", 25)
            if params.get("seed") is None:
                params["seed"] = 0
            for option in ("bpm", "keyscale"):
                if params.get(option) is None:
                    params.pop(option, None)
        elif kind not in ("text", "studio_video") and params.get("seed") is None:
            params["seed"] = new_seed()  # fixed now, so a resumed job continues the same picture
        if kind == "voice_lora":
            # Only references are allowed. Reject invalid or oversized submissions before staging thousands of links.
            clips = body.get("clips")
            if not isinstance(clips, list) or not 1 <= len(clips) <= workflows().MAX_VOICE_CLIPS:
                raise JobError(f"clips must list 1..{workflows().MAX_VOICE_CLIPS} uploaded audio file IDs")
            if any(not isinstance(v, str) or not re.fullmatch(r"file_[0-9a-f]{16}", v)
                   for v in (body.get("manifest"), *clips)):
                raise JobError("voice_lora requires uploaded file IDs for manifest and clips")
            workflows().check_voice_params(params, JobError)
        job_id = new_id()
        d = k.jobs.dir(job_id) / "in"
        inputs = {}
        try:
            for name, (media, many) in INPUTS[kind].items():
                v = body.get(name)
                if v in (None, "", []):
                    continue
                if many:
                    if not isinstance(v, list):
                        v = [v]
                    inputs[name] = [await k.files.resolve_input(p, x, d, f"{name}_{i}", media) for i, x in enumerate(v)]
                else:
                    inputs[name] = await k.files.resolve_input(p, v, d, name, media)
            if kind != "text":
                validate_media(kind, params, inputs)
        except BaseException:
            k.jobs.discard_unpublished(job_id)
            raise
        job = k.jobs.prepare(p, kind, model, params, priority, inputs, idem_key, webhook, request_id, job_id)
        return job

    async def get(self, p, job_id):
        j = await self.k.jobs.owned(p, job_id)
        rows = await self.k.sched.queue_view() if j["state"] == "queued" else []
        return job_view(j, scheduling=next((r for r in rows if r.get("job_id") == job_id), None))

    async def eta(self, j):
        if j["state"] != "queued":
            return None
        for row in await self.k.sched.queue_view():
            if row.get("job_id") == j["id"]:
                return row.get("eta_s")
        return None

    async def list(self, p, state=None, kind=None, mine=True, limit=50):
        key = p.key_id if (mine or not p.is_owner) else None
        schedule = {r.get("job_id"): r for r in await self.k.sched.queue_view()}
        return [job_view(j, scheduling=schedule.get(j["id"])) for j in await self.k.jobs.list(key, state, kind, limit)]

    async def pause(self, p, job_id):
        async with self.k.sched._tick_lock:
            return await self._pause(p, job_id)

    async def _pause(self, p, job_id):
        k = self.k
        j = await k.jobs.owned(p, job_id)
        if j["state"] == "queued":
            await k.sched.withdraw_text_job(job_id)
            if job_id in k.sched.runs:
                await k.sched.command(job_id, "pause", actor=p.name, reason="paused by owner of the job")
            else:
                await k.jobs.set(job_id, "paused", actor=p.name, reason="paused while queued", paused_by="user")
        elif j["state"] == "running":
            await k.sched.command(job_id, "pause", actor=p.name, reason="paused by owner of the job")
        elif j["state"] in ("paused", "pausing"):
            pass
        else:
            raise JobError(f"can't pause a {j['state']} job", 409)
        return await self.get(p, job_id)

    async def resume(self, p, job_id):
        k = self.k
        j = await k.jobs.owned(p, job_id)
        if j["state"] == "paused":
            await k.jobs.set(job_id, "queued", actor=p.name, reason="resumed", paused_by=None, enqueued=k.clock())
            k.sched.poke()
        elif j["state"] not in ("queued", "running"):
            raise JobError(f"can't resume a {j['state']} job", 409)
        return await self.get(p, job_id)

    async def cancel(self, p, job_id):
        async with self.k.sched._tick_lock:
            return await self._cancel(p, job_id)

    async def _cancel(self, p, job_id):
        k = self.k
        j = await k.jobs.owned(p, job_id)
        if j["state"] in ("queued", "paused"):
            await k.sched.withdraw_text_job(job_id)
            if job_id in k.sched.runs:
                await k.sched.command(job_id, "cancel", actor=p.name, reason="cancelled")
            else:
                await k.jobs.set(job_id, "cancelled", actor=p.name, reason="cancelled")
                k.jobs.purge(job_id)
        elif j["state"] in ("running", "pausing", "preempting"):
            await k.sched.command(job_id, "cancel", actor=p.name, reason="cancelled")
        elif j["state"] not in ("cancelling", "cancelled"):
            raise JobError(f"can't cancel a {j['state']} job", 409)
        return await self.get(p, job_id)

    async def cancel_many(self, p, state=None, kind=None):
        states = state or "queued,paused,running"
        jobs = await self.k.jobs.list(p.key_id, states, kind, 500)
        done = []
        for j in jobs:
            try:
                await self.cancel(p, j["id"])
                done.append(j["id"])
            except JobError:
                pass
        return {"cancelled": done}

    async def set_priority(self, p, job_id, priority):
        k = self.k
        j = await k.jobs.owned(p, job_id)
        if j["state"] in FINAL:
            raise JobError(f"job is {j['state']}", 409)
        req = parse_priority(priority)
        owner = await k.keys.get(j["key_id"]) or p
        eff = owner.effective_priority(req)
        await k.jobs.set(job_id, priority_req=req, priority=eff)
        k.log.job_event(job_id, "priority", actor=p.name, reason=f"P{eff} (asked P{req})")
        k.sched.poke()
        return await self.get(p, job_id)

    async def events(self, p, job_id):
        await self.k.jobs.owned(p, job_id)
        return await self.k.log.job_events(job_id)

    async def wait(self, p, job_id, timeout=50.0):
        """Long-poll: returns when the job finishes, pauses, or `timeout` passes."""
        k = self.k
        timeout = max(0.0, min(float(timeout), 300.0))
        deadline = time.monotonic() + timeout
        with k.bus.subscribe() as q:
            while True:
                j = await k.jobs.owned(p, job_id)
                if j["state"] in FINAL or j["state"] == "paused":
                    return job_view(j)
                left = deadline - time.monotonic()
                if left <= 0:
                    return await self.get(p, job_id)
                try:
                    while True:
                        topic, ev = await asyncio.wait_for(q.get(), left)
                        if topic == "job" and ev["job_id"] == job_id:
                            break
                except asyncio.TimeoutError:
                    pass

    # ---------------------------------------------------------------- status
    async def status(self, p) -> dict:
        k = self.k
        running = [job_view(j) for j in await k.jobs.active()]
        queued = await k.jobs.waiting()
        owner = p is not None and p.is_owner
        if not owner:
            running = [j if p and j["project"] == p.name else
                       {"kind": j["kind"], "model": j["model"], "state": j["state"], "priority": j["priority"],
                        "project": "(another project)", "progress": None if j["kind"] == "voice_lora" else j["progress"]}
                       for j in running]
        depth: dict = {}
        for row in await k.sched.queue_view():
            key = f"{row['engine']}/P{row['priority']}"
            depth[key] = depth.get(key, 0) + 1
        return {"mode": k.sched.mode_view(), "engines": k.engines.view(), "resources": k.resources.latest,
                "running_jobs": running, "text_streams": k.sched.streams_view(p) if p else
                [{**x, "project": "(another project)", "id": None} for x in k.sched.streams_view()],
                "queued": {"total": len(queued), "by_engine_priority": depth,
                           "mine": sum(1 for j in queued if p and j["key_id"] == p.key_id)},
                "paused": len(await k.jobs.list(None if owner else (p.key_id if p else "-"), "paused", None, 500)),
                "you": p and {"project": p.name, "tier": p.tier.name, "max_priority": f"P{p.tier.ceiling}"}}

    async def queue(self, p, engine=None):
        rows = await self.k.sched.queue_view(engine)
        if p is None or not p.is_owner:
            for r in rows:
                if p is None or r.get("project") != p.name:
                    r.update(job_id=None, stream=None, project="(another project)")
        return rows

    def models(self) -> list[dict]:
        k = self.k
        cur = k.sched.state.current
        text_mode = k.sched.coding_mode
        out = [{"id": "text", "object": "model", "owned_by": "karspark", "capability": "text",
                "serves": k.cfg.modes[text_mode].text, "modes": [text_mode],
                "loaded": cur == text_mode and all(k.engines.ready(rid) for rid in k.cfg.modes[text_mode].engines),
                "note": "DeepSeek V4.1 Flash; coding permission required; waits for the five-minute grace in content mode"}]
        defaults = {"image": default_model("image"), "layers": default_model("layers"), "video": default_model("video"),
                    "talking_video": default_model("talking_video"), "studio_video": default_model("studio_video"),
                    "upscale_image": default_model("upscale_image"), "upscale_video": default_model("upscale_video"),
                    "remove_background": default_model("remove_background"), "depth": default_model("depth"),
                    "inpaint": default_model("inpaint"), "transcription": default_model("transcription"),
                    "speaker_similarity": default_model("speaker_similarity"), "music": default_model("music"),
                    "voice_lora": default_model("voice_lora")}
        for model, rids in k.cfg.model_index.items():
            r = k.cfg.recipes[rids[0]]
            caps = [c for c in r.capabilities if c == "text" or model in k.cfg.capability_models(c)]
            if r.kind == "media":
                caps = [c for c in r.capabilities if model in default_model_list(c)]
            modes = k.cfg.mode_of_model(model)
            if not modes:                   # a recipe kept aside (e.g. a bake-off challenger): not callable
                continue
            manual = r.kind == "text" and all(k.cfg.modes[m].sticky for m in modes)
            out.append({"id": model, "object": "model", "owned_by": "karspark", "capability": caps, "modes": modes,
                        "loaded": any(k.engines.ready(rid) for rid in rids) and cur in modes,
                        "validation_only": manual or model in ("indicf5-lora", "indic-speak-lora", "svara-tts-v1-lora") or (
                            model == "indic-transcribe-core" and not k.cfg.transcription_validated),
                        **({"note": "Owner selects the mode explicitly; text requires a coding-authorised key"} if manual else {}),
                        **({"owner_only": True} if model in ("indicf5-lora", "indic-speak-lora", "svara-tts-v1-lora") else {}),
                        "default_for": [c for c, m in defaults.items() if m == model]})
        return out

    async def usage(self, p, since=None):
        since = since or time.time() - 30 * 86400
        rows = await self.k.log.usage(since, None if p.is_owner else p.key_id)
        return {"since": since, "rows": rows}


def default_model_list(cap):
    from .api_common import workflows
    return workflows().MODELS.get(cap, [])


def user_message(prompt: str, images: list[Path] | None = None) -> dict:
    """The user turn; images (local files) go first as data URLs, the way vision models expect them."""
    if not images:
        return {"role": "user", "content": prompt}
    parts = []
    for path in images:
        raw = path.read_bytes()
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:{sniff(raw[:64])[0]};base64,{base64.b64encode(raw).decode()}"}})
    return {"role": "user", "content": parts + [{"type": "text", "text": prompt}]}


def response_format(json_schema) -> dict:
    """json_schema (a JSON Schema object) -> the OpenAI response_format vLLM enforces while decoding."""
    if not isinstance(json_schema, dict):
        raise JobError("json_schema must be a JSON Schema object")
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": json_schema, "strict": True}}


async def complete(k, p, prompt=None, system=None, messages=None, model="text", max_tokens=None,
                   reasoning_effort=None, temperature=None, priority=None, timeout=1800.0, images=None,
                   json_schema=None) -> dict:
    """One non-streamed chat completion through the scheduler (MCP generate_text, the dashboard).
    images: local image files for a vision model; json_schema: constrain the answer to that schema."""
    import uuid

    model, coding = k.sched.resolve_text_model(p, model or "text")
    msgs = list(messages or [])
    if not msgs:
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append(user_message(prompt or "", images))
    prio = 0 if coding else p.effective_priority(parse_priority(priority))
    eng, s = await asyncio.wait_for(k.sched.acquire_text(p, model, prio, "mcp_" + uuid.uuid4().hex[:10], coding), timeout)
    try:
        body = {"model": eng.served_name, "messages": msgs}
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        if temperature is not None:
            body["temperature"] = float(temperature)
        if reasoning_effort:
            body["chat_template_kwargs"] = {"enable_thinking": reasoning_effort not in ("none", "off")}
        if json_schema is not None:
            body["response_format"] = response_format(json_schema)
        try:
            r = await k.http.post(eng.base_url + "/v1/chat/completions", json=body, timeout=timeout)
        except httpx.TimeoutException:
            raise JobError(f"no answer within {timeout:.0f} s; submit long writing as a text job "
                           "(POST /v1/jobs type=text, or reasoning_effort='none')", 504)
    finally:
        k.sched.release_text(s)
    if r.status_code != 200:
        raise JobError(f"text engine said {r.status_code}: {r.text[:500]}", 502)
    data = r.json()
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    k.ratelimit.charge_tokens(p, usage.get("total_tokens", 0))
    return {"text": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
            "tool_calls": msg.get("tool_calls"), "model": eng.served_name, "usage": usage,
            "finish_reason": data["choices"][0].get("finish_reason")}
