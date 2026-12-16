"""Workers carry out one running job on its engine and report how it ended.

  media  -> the ComfyUI adapter's job API (POST /v1/run, poll /v1/jobs/{id}, pause/cancel at a step)
  text   -> the text engine's OpenAI API, streamed; a pause keeps the partial text and resume continues it
            (continue_final_message), so no generated token is lost

A worker returns {"state": succeeded|paused|cancelled|failed|lost, ...}; the scheduler owns state changes.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid

import httpx

from .loopguard import LoopGuard
from .service import response_format, user_message
from .policy import family

POLL_S = 1.0
FAST_POLL_S, FAST_POLL_FOR_S = 0.1, 5.0
LOST_AFTER_S = 30
MEMORY_WAIT_S = 60
MUSIC_HEADROOM_GIB = 20  # Admission floor for the bounded ACE-Step cue worker on unified memory.


class Workers:
    def __init__(self, cfg, jobs, files, keys, engines, log, bus, http: httpx.AsyncClient | None = None):
        self.cfg, self.jobs, self.files, self.keys, self.engines = cfg, jobs, files, keys, engines
        self.log, self.bus = log, bus
        self.http = http or httpx.AsyncClient(timeout=httpx.Timeout(30, read=600))
        self.stops: dict[str, asyncio.Event] = {}
        self.signalled: dict[str, str] = {}

    async def run(self, job, eng, run) -> dict:
        self.stops[job["id"]] = asyncio.Event()
        self.signalled.pop(job["id"], None)
        try:
            if job["kind"] == "text":
                return await self._text(job, eng, run)
            batch = getattr(run, "batch", None)
            if batch is not None:
                if batch.task is None:
                    work = self._follow_batch(batch.runs, eng) if batch.adopted else self._speech_batch(batch.runs, eng)
                    batch.task = asyncio.create_task(work)
                return (await asyncio.shield(batch.task))[job["id"]]
            return await self._comfy(job, eng, run)
        finally:
            self.stops.pop(job["id"], None)
            self.signalled.pop(job["id"], None)

    async def signal(self, run):
        """A pause/preempt/switch/cancel command arrived for a running job."""
        jid = run.job["id"]
        ev = self.stops.get(jid)
        if ev:
            ev.set()
        if run.job["kind"] != "text" and run.engine:
            eng = self.cfg.recipes[run.engine]
            action = "cancel" if run.command == "cancel" else "pause"
            if self.signalled.get(jid) == action:
                return
            try:
                r = await self.http.post(f"{eng.base_url}/v1/jobs/{jid}/{action}", timeout=10)
                if r.status_code == 202:
                    self.signalled[jid] = action
            except httpx.HTTPError:
                pass  # retried by the poll loop

    # ---------------------------------------------------------------- media (ComfyUI)
    @staticmethod
    def _withdrawn(run):
        return {"state": "cancelled" if run.command == "cancel" else "paused", "backend_stopped": True}

    @staticmethod
    def _media_body(job):
        return {"job_id": job["id"], "run_id": uuid.uuid4().hex[:12], "kind": job["kind"],
                "params": {**job["params"], "model": job["model"]}, "inputs": job["inputs"]}

    async def _speech_batch(self, runs, eng):
        stopped = lambda: all(run.command for run in runs)
        if stopped():
            return {run.job["id"]: self._withdrawn(run) for run in runs}
        problem = await self._prepare_media(eng, self.engines.engines[eng.id], None, stopped)
        if problem is not None and problem["state"] != "withdrawn":
            return {run.job["id"]: problem for run in runs}
        ready = [run for run in runs if not run.command]
        results = {run.job["id"]: self._withdrawn(run) for run in runs if run.command}
        if len(ready) == 4:
            try:
                reply = await self.http.post(f"{eng.base_url}/v1/run_batch",
                                             json={"jobs": [self._media_body(run.job) for run in ready]}, timeout=60)
            except httpx.HTTPError as ex:
                failure = {"state": "lost", "error": f"batch adapter unreachable: {ex!r}"}
                return {**results, **{run.job["id"]: failure for run in ready}}
            if reply.status_code == 202:
                for run in ready:
                    self.signalled.pop(run.job["id"], None)
                return {**results, **await self._follow_batch(ready, eng)}
            if reply.status_code != 400:
                failure = {"state": "lost", "error": f"batch adapter said {reply.status_code}"}
                return {**results, **{run.job["id"]: failure for run in ready}}
        # Any rejected group or lane withdrawn before submission falls back to
        # individual jobs, without releasing the common media reservation.
        for run in ready:
            result = await self._comfy(run.job, eng, run)
            results[run.job["id"]] = result
            if result["state"] == "lost" or (result["state"] == "failed" and not result.get("backend_stopped")):
                for remaining in ready:
                    results.setdefault(remaining.job["id"], result)
                break
        return results

    async def _follow_batch(self, runs, eng):
        completed = await asyncio.gather(*(self._comfy(run.job, eng, run, admitted=True) for run in runs),
                                         return_exceptions=True)
        return {run.job["id"]: result if isinstance(result, dict) else {
            "state": "lost", "error": f"cannot confirm batch lane completion: {result!r}"}
            for run, result in zip(runs, completed, strict=True)}

    async def _prepare_media(self, eng, e, fam, stop):
        # The shared media slot covers cache eviction as well as inference. Fish's FP32
        # reference encoder can exhaust unified memory with an idle LTX family cached.
        # Reattaching an already executing Fish job must never disturb sibling engines.
        evictions = []
        if eng.family_cache and e.loaded_model != fam and (fam or e.loaded_model is None):
            evictions.append(e)
        elif not eng.family_cache:
            evictions.extend(other for other in self.engines.engines.values()
                             if other.recipe.family_cache and self.engines.ready(other.recipe.id)
                             and other.loaded_model != "")
        for cached in evictions:
            try:
                freed = await self.http.post(f"{cached.recipe.base_url}/v1/free", timeout=60)
                freed.raise_for_status()
                if freed.json().get("ok") is not True:
                    raise ValueError("adapter did not acknowledge eviction")
            except (httpx.HTTPError, ValueError) as ex:
                return {"state": "lost", "error": f"cannot confirm family eviction: {ex!r}",
                        "unconfirmed_engines": [cached.recipe.id]}
            cached.loaded_model = ""  # confirmed empty; None means unknown after adoption
            self.log.scheduler_event("family_evicted", engine=cached.recipe.id, for_engine=eng.id)
        required_gib = 0 if eng.family_cache else eng.memory_gib
        if fam in ("indicf5-lora", "indic-speak-lora", "svara-tts-v1-lora"):
            required_gib = 50  # Full ComfyUI budget before the owner pilot, including activation peaks.
        elif fam == "ace-music-v1-flash":
            required_gib = 30  # Allow for both model stages, decoding and CUDA allocation peaks.
        elif fam == "acestep-v15-xl-base":
            required_gib = MUSIC_HEADROOM_GIB
        if required_gib:
            # Comfy acknowledges an asynchronous unload. Wait for actual whole-box headroom
            # before these workers allocate GPU weights and activations.
            deadline = time.monotonic() + MEMORY_WAIT_S
            while self.engines.mem_free() < required_gib:
                if stop():
                    return {"state": "withdrawn", "backend_stopped": True}
                if time.monotonic() >= deadline:
                    return {"state": "failed", "backend_stopped": True, "error": {
                        "message": f"insufficient memory for {eng.id}: need {required_gib:g} GiB available"}}
                await asyncio.sleep(POLL_S)
        return None

    async def _comfy(self, job, eng, run, *, admitted=False) -> dict:
        jid = job["id"]
        e = self.engines.engines[eng.id]
        fam = family(job["model"])
        family_start = time.monotonic()
        changing_family = eng.family_cache and bool(fam) and e.loaded_model != fam
        family_load_s = None
        # Reattach before freeing caches: a detached engine may still be executing this very job.
        try:
            previous = await self.http.get(f"{eng.base_url}/v1/jobs/{jid}", timeout=10)
        except httpx.HTTPError as ex:
            return {"state": "lost", "error": f"adapter unreachable: {ex!r}"}
        following = previous.status_code == 200 and previous.json().get("state") == "running"
        if previous.status_code == 200:
            saved = previous.json()
            if saved.get("state") == "succeeded":
                return {"state": "succeeded", "outputs": await self._register(job, saved.get("outputs") or [])}
            if admitted and saved.get("state") in ("failed", "paused", "cancelled"):
                return {**saved, "backend_stopped": True}
        if admitted and not following:
            return {"state": "lost", "error": "accepted Fish batch lane is missing"}
        if not following:
            if job["kind"] == "voice_lora":
                # Check the current tier again on dispatch, including thermal resume or recovery.
                principal = await self.keys.get(job["key_id"])
                if not principal or not principal.is_owner:
                    return {"state": "failed", "backend_stopped": True,
                            "error": {"message": "voice_lora requires an active owner key"}}
            problem = await self._prepare_media(eng, e, fam, lambda: run.command)
            if problem is not None and problem["state"] != "withdrawn":
                return problem
            if run.command:
                return self._withdrawn(run)
        body = self._media_body(job)
        try:
            r = httpx.Response(409) if following else await self.http.post(f"{eng.base_url}/v1/run", json=body, timeout=60)
        except httpx.HTTPError as ex:
            return {"state": "lost", "error": f"adapter unreachable: {ex!r}"}
        if r.status_code == 400:
            return {"state": "failed", "backend_stopped": True, "error": r.json().get("error", {"message": r.text})}
        if r.status_code == 409:  # still running from before a core restart: just follow it
            pass
        elif r.status_code != 202:
            return {"state": "lost", "error": f"adapter said {r.status_code}: {r.text[:500]}"}
        if not following and r.status_code == 202:
            # A command can race /run: acknowledgements from an earlier attempt cannot
            # stand in for signalling the newly accepted run. A 409 never confirms a stop.
            self.signalled.pop(jid, None)
        if run.command:
            await self.signal(run)
        if eng.family_cache and fam:
            e.loaded_model = fam
        last_ok, last_progress = time.monotonic(), None
        started = last_ok
        while True:
            # poll fast for the first seconds: cut-outs, depth and fills finish in ~1 s, and a 1 s poll would leave
            # the GPU idle for half of each one in a batch of hundreds
            await asyncio.sleep(min(FAST_POLL_S, POLL_S) if time.monotonic() - started < FAST_POLL_FOR_S else POLL_S)
            if run.command:
                await self.signal(run)
            try:
                s = await self.http.get(f"{eng.base_url}/v1/jobs/{jid}", timeout=10)
            except httpx.HTTPError:
                if time.monotonic() - last_ok > LOST_AFTER_S:
                    return {"state": "lost", "error": "adapter stopped answering"}
                continue
            if s.status_code == 404:
                return {"state": "lost", "error": "engine restarted"}
            last_ok = time.monotonic()
            st = s.json()
            prog = st.get("progress")
            if changing_family and not following and family_load_s is None and (prog or {}).get("step", 0) >= 1:
                family_load_s = round(time.monotonic() - family_start, 2)
            if prog and prog != last_progress:
                last_progress = prog
                await self.jobs.db.update("jobs", "id", jid, {"progress": prog})
                self.bus.publish("progress", {"job_id": jid, "progress": prog})
            state = st.get("state")
            if state == "running":
                continue
            if job["kind"] in ("studio_video", "music", "voice_lora") and state in ("paused", "cancelled", "failed", "succeeded"):
                # These workers exit and release their weights before the adapter publishes the state.
                e.loaded_model = ""
            if state == "succeeded":
                return {"state": "succeeded", "outputs": await self._register(job, st.get("outputs") or []),
                        "progress": prog, "family": fam, "family_load_s": family_load_s}
            if state in ("paused", "cancelled"):
                return {"state": state, "progress": prog}
            return {"state": "failed", "backend_stopped": state == "failed",
                    "error": st.get("error") or {"message": "media adapter job failed"}}

    async def _register(self, job, paths):
        p = await self.keys.get(job["key_id"])
        out = []
        for rel in paths:
            path = self.jobs.data / "jobs" / rel
            if not path.is_file() or not str(path.resolve()).startswith(str(self.jobs.dir(job["id"]).resolve())):
                continue
            f = await self.files.register_output(p, job["id"], path)
            out.append(file_view(f))
        return out

    # ---------------------------------------------------------------- text jobs
    async def _text(self, job, eng, run) -> dict:
        jid = job["id"]
        params = job["params"]
        prev = (job.get("progress") or {}).get("partial") or ""
        reasoning_prev = (job.get("progress") or {}).get("reasoning") or ""
        messages = list(params.get("messages") or [])
        if not messages:
            if params.get("system"):
                messages.append({"role": "system", "content": params["system"]})
            images = [self.jobs.dir(jid) / "in" / n for n in (job.get("inputs") or {}).get("images") or []]
            messages.append(user_message(params.get("prompt", ""), images))
        body = {k: v for k, v in params.items()
                if k not in ("messages", "prompt", "system", "model", "reasoning_effort", "json_schema")}
        body.update({"model": eng.served_name or job["model"], "stream": True, "messages": messages})
        if params.get("json_schema") is not None:
            body["response_format"] = response_format(params["json_schema"])
        if params.get("reasoning_effort") in ("none", "off"):
            body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        elif params.get("reasoning_effort"):
            body.setdefault("chat_template_kwargs", {})["enable_thinking"] = True
        if prev:
            body["messages"] = messages + [{"role": "assistant", "content": prev}]
            body["continue_final_message"], body["add_generation_prompt"] = True, False
            if body.get("max_tokens"):   # only a cap the caller set; core sets none
                body["max_tokens"] = max(256, body["max_tokens"] - (job.get("progress") or {}).get("tokens", 0))
        text, reasoning, tokens, usage, finish = prev, reasoning_prev, (job.get("progress") or {}).get("tokens", 0), None, None
        stop = self.stops[jid]
        guard = LoopGuard()
        last_save = time.monotonic()
        try:
            async with self.http.stream("POST", f"{eng.base_url}/v1/chat/completions", json=body,
                                        timeout=httpx.Timeout(30, read=900)) as r:
                if r.status_code != 200:
                    return {"state": "failed", "error": {"message": f"engine said {r.status_code}",
                                                         "detail": (await r.aread()).decode()[:2000]}}
                async for line in r.aiter_lines():
                    if stop.is_set():
                        break
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    try:
                        chunk = json.loads(line[6:])
                    except ValueError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("content"):
                            text += d["content"]
                            tokens += 1
                            guard.feed(d["content"])
                        if d.get("reasoning_content") or d.get("reasoning"):
                            reasoning += d.get("reasoning_content") or d.get("reasoning")
                            guard.feed(d.get("reasoning_content") or d.get("reasoning"))
                        finish = ch.get("finish_reason") or finish
                    if guard.block:
                        break               # leaving the stream closes it: vLLM aborts the request
                    if time.monotonic() - last_save > 2:
                        last_save = time.monotonic()
                        prog = {"partial": text, "reasoning": reasoning, "tokens": tokens}
                        await self.jobs.db.update("jobs", "id", jid, {"progress": prog})
                        self.bus.publish("progress", {"job_id": jid, "progress": {"tokens": tokens}})
        except httpx.HTTPError as ex:
            if not stop.is_set():
                return {"state": "lost", "error": f"text engine: {ex!r}",
                        "progress": {"partial": text, "reasoning": reasoning, "tokens": tokens}}
        prog = {"partial": text, "reasoning": reasoning, "tokens": tokens}
        if stop.is_set():
            if run.command == "cancel":
                return {"state": "cancelled"}
            await self.jobs.db.update("jobs", "id", jid, {"progress": prog})
            return {"state": "paused", "progress": prog}
        if guard.block:
            return {"state": "failed", "progress": prog, "error": {
                "message": guard.reason() + "; the partial output is in progress", "reasoning_chars": len(reasoning)}}
        if not text.strip() and finish == "length":
            cap = f"the max_tokens you set ({body['max_tokens']})" if body.get("max_tokens") else "the context window"
            return {"state": "failed", "progress": prog, "error": {
                "message": f"the model spent {cap} reasoning and wrote no answer; "
                           "raise or drop max_tokens, or set reasoning_effort='none'", "reasoning_chars": len(reasoning)}}
        out_dir = self.jobs.dir(jid) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "output.txt").write_text(text)
        p = await self.keys.get(job["key_id"])
        f = await self.files.register_output(p, jid, out_dir / "output.txt")
        return {"state": "succeeded", "progress": {"tokens": tokens, "finish_reason": finish, "usage": usage},
                "outputs": [{**file_view(f), "text": text, "reasoning": reasoning or None}]}

    # ---------------------------------------------------------------- webhooks
    async def notify(self, job):
        if not job or not job.get("webhook") or job["state"] not in ("succeeded", "failed", "cancelled", "paused"):
            return
        asyncio.create_task(self._post_webhook(job))

    async def _post_webhook(self, job):
        from .api_common import job_view
        payload = {"type": f"job.{job['state']}", "job": job_view(job)}
        for attempt in range(3):
            try:
                r = await self.http.post(job["webhook"], json=payload, timeout=10)
                if r.status_code < 500:
                    self.log.job_event(job["id"], "webhook", reason=f"HTTP {r.status_code}")
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2 ** attempt * 5)
        self.log.job_event(job["id"], "webhook", reason="failed after 3 tries")


def file_view(f):
    return {"file_id": f["id"], "name": f["name"], "mime": f["mime"], "size": f["size"],
            "url": f"/v1/files/{f['id']}/content"}
