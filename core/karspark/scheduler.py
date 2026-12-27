"""Scheduler runtime: owns the GPU. One asyncio loop decides the mode, starts and stops engines, dispatches
media jobs, leases text slots, preempts and enforces timeouts. All rules live in policy.py.

Everything that changes state runs on the event loop, so there are no locks around scheduler state; the
only lock is the engine manager's, which serialises container starts and stops.
"""
from __future__ import annotations

import asyncio
import contextlib
import time

import httpx
from dataclasses import dataclass, field

from . import policy
from .config import Config, Recipe
from .engines import READY, EngineError
from .jobs import JobError
from .policy import FairShare, Item, ModeState


@dataclass
class TextWaiter:
    item: Item
    model: str
    coding: bool
    fut: asyncio.Future
    project: str


@dataclass
class Stream:
    id: str
    project: str
    model: str
    engine: str
    priority: int
    started: float
    tokens: int = 0
    coding: bool = False


CANCEL_FORCE_S = 120


@dataclass
class Run:
    job: dict
    engine: str
    task: asyncio.Task | None = None
    command: str | None = None        # pause | preempt | cancel | switch
    reason: str | None = None
    actor: str | None = None
    started: float = field(default_factory=time.time)
    command_t: float = 0.0            # when the command was given (a cancel the engine never confirms is forced)
    thermal_notified: bool = False
    batch: SpeechBatch | None = None


@dataclass
class SpeechBatch:
    runs: list[Run] = field(default_factory=list)
    task: asyncio.Task | None = None
    recovery: asyncio.Task | None = None
    adopted: bool = False


class Scheduler:
    def __init__(self, cfg: Config, db, jobs, files, engines, log, bus, keys, workers, clock=time.time,
                 tick_s=1.0, thermal=lambda: None):
        self.cfg, self.db, self.jobs, self.files, self.engines = cfg, db, jobs, files, engines
        self.thermal = thermal                    # () -> hottest thermal zone in C, or None (no sensor)
        self.thermal_hold: dict | None = None     # set while media waits for the box to cool
        self.log, self.bus, self.keys, self.workers, self.clock, self.tick_s = log, bus, keys, workers, clock, tick_s
        s = cfg.sched
        self.coding_mode = next((m.name for m in cfg.modes.values() if m.coding), None)
        self.state = ModeState(current=s.default_mode, since=clock(), last_activity=clock())
        self.switching: str | None = None
        self.switch_reason: str | None = None
        self._tick_lock = asyncio.Lock()  # the loop and request_mode() both tick; one at a time (one switch)
        self.fair_media = FairShare()
        self.fair_text: dict[str, FairShare] = {}
        self.text_waiters: list[TextWaiter] = []
        self.streams: dict[str, Stream] = {}
        self.realtime: int = 0  # live ASR/TTS sessions; they hold the mode like streams
        self.text_active: dict[str, int] = {}
        self.runs: dict[str, Run] = {}
        self.durations: dict[str, float] = {}     # "kind:model" -> EWMA seconds
        self.switch_costs: dict[str, float] = {}  # target mode -> seconds
        self.wake = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.switch_task: asyncio.Task | None = None
        self.started = False
        self.family_since = clock()
        self.family_last_used = clock()
        self.family_loads: dict[str, float] = {}
        self.family_wait_until: float | None = None
        self.blocked_engines: set[str] = set()
        self.switch_error: dict | None = None

    # ---------------------------------------------------------------- lifecycle
    async def start(self, adopt=True):
        saved = await self.db.kv_get("mode")
        if saved:
            saved["current"] = {"coding": "text", "creative": "content", "fish-speech": "content",
                                "production-media": "content"}.get(saved.get("current"), saved.get("current"))
            if saved.get("pending") and saved["pending"]["mode"] not in self.cfg.modes:
                saved["pending"] = None
            saved["text_requested_at"] = None  # synchronous waiters did not survive; durable jobs re-establish demand
        if saved and saved.get("current") in self.cfg.modes:
            self.state = ModeState(**{**saved, "pending": saved.get("pending")})
        self.durations = await self.db.kv_get("durations", {})
        self.family_loads = await self.db.kv_get("family_loads", {})
        self.switch_costs = await self.db.kv_get("switch_costs", {})
        recovering = await self.jobs.active()
        self.jobs.last_created = (await self.db.one("SELECT COALESCE(MAX(created),0) AS t FROM jobs"))["t"]
        await self.jobs.recover()
        for j in await self.db.all("SELECT * FROM jobs WHERE state IN ('queued','paused')"):
            if j["model"] == "text":
                await self.db.update("jobs", "id", j["id"], {"model": self.cfg.modes[self.coding_mode].text})
            elif not self.cfg.mode_of_model(j["model"]):
                await self.jobs.set(j["id"], "failed", actor="karspark", reason="model retired from active modes",
                                    error={"message": f"model {j['model']} is no longer active; choose GET /v1/models"})
        if adopt:
            await self.engines.adopt()
        running = {rid for rid, e in self.engines.engines.items() if e.state == READY}
        # A healthy subset may itself be another mode (e.g. Comfy-only media).
        # Do not adopt that subset when stale engines from the saved mode remain.
        alive = [rid for rid, e in self.engines.engines.items() if await self.engines.runner.running(e.recipe)]
        match = next((m for m in self.cfg.modes.values()
                      if running and set(m.engines) == running == set(alive)), None)
        # Reattach surviving media before considering any new work or stopping an adopted engine.
        # A crash can leave four jobs marked running before any are admitted.
        # Probe each lane and adopt only actual backend work, or a completed WAV.
        fish_adopted = SpeechBatch(adopted=True)
        for old in recovering:
            if old["kind"] == "text":
                continue
            eng = next((r for r in self.cfg.recipes.values() if old["model"] in r.models), None)
            job = await self.jobs.get(old["id"])
            if not eng or not self.engines.ready(eng.id):
                continue
            if eng.id == "fish-drama-3:speech" and eng.slots == 4:
                state = await self._fish_backend_state(eng, job["id"])
                if state in ("running", "unknown") or (state == "succeeded" and job["state"] == "queued"):
                    run = await self._mark_running(job, eng, "reattach surviving Fish lane", fish_adopted)
                    fish_adopted.runs.append(run)
                    if old["state"] in ("cancelling", "pausing"):
                        cmd = "cancel" if old["state"] == "cancelling" else "pause"
                        await self.command(job["id"], cmd, "karspark", "restore the request after restart")
            elif job["state"] == "queued":
                await self._start_run(job, eng, "reattach surviving backend")
        for run in fish_adopted.runs:
            run.task = asyncio.create_task(self._run_job(run, self.cfg.recipes[run.engine]))
        if match:
            self.state.current = match.name
            self.state.last_activity = self.clock()
        else:
            if not alive and self.state.current != self.cfg.sched.default_mode:
                # a cold boot (no engine survived): start in the default mode, not wherever we were
                self.log.scheduler_event("cold_start", saved=self.state.current, mode=self.cfg.sched.default_mode)
                self.state.current, self.state.pending, self.state.pinned_until = self.cfg.sched.default_mode, None, 0
            self._begin_switch(self.state.current, "startup")
        self.task = asyncio.create_task(self._loop())
        self.started = True

    async def _fish_backend_state(self, eng, jid):
        try:
            r = await self.workers.http.get(f"{eng.base_url}/v1/jobs/{jid}", timeout=10)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()["state"]
        except (httpx.HTTPError, ValueError, KeyError):
            # Unknown backend ownership retains the GPU reservation until the
            # worker confirms completion or recovery stops Fish.
            return "unknown"

    async def stop(self):
        tasks = {t for t in (self.task, self.switch_task, *[r.task for r in self.runs.values()]) if t}
        tasks.update(t for r in self.runs.values() if r.batch for t in (r.batch.task, r.batch.recovery) if t)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._persist()

    async def _persist(self):
        st = self.state
        await self.db.kv_set("mode", {"current": st.current, "since": st.since, "last_coding": st.last_coding,
                                      "last_activity": st.last_activity, "pinned_until": st.pinned_until,
                                      "pending": st.pending, "text_requested_at": st.text_requested_at})
        await self.db.kv_set("durations", self.durations)
        await self.db.kv_set("family_loads", self.family_loads)
        await self.db.kv_set("switch_costs", self.switch_costs)

    def poke(self):
        self.wake.set()

    async def _loop(self):
        while True:
            try:
                await asyncio.wait_for(self.wake.wait(), self.tick_s)
            except asyncio.TimeoutError:
                pass
            self.wake.clear()
            try:
                await self.tick()
            except Exception as e:  # the loop must survive anything
                self.log.scheduler_event("error", error=repr(e))

    # ---------------------------------------------------------------- the decision step
    async def tick(self):
        async with self._tick_lock:
            await self._tick()

    async def _tick(self):
        now = self.clock()
        if self.runs or self.streams or self.realtime:
            self.state.last_activity = now
        await self._timeouts(now)
        await self._thermal_pause()
        if self.switching:
            return
        for w in list(self.text_waiters):
            if not w.fut.done():
                principal = await self.keys.get(w.item.key_id)
                if not principal or not principal.can_code:
                    w.fut.set_exception(JobError("text key revoked or coding permission removed", 403))
                elif not w.coding and not self._model_mode_ok(w.model):
                    w.fut.set_exception(JobError("select the model's mode before sending text requests", 409))
        queued = await self.jobs.waiting()
        authorised = []
        for j in queued:
            if j["kind"] == "text":
                principal = await self.keys.get(j["key_id"])
                if not principal or not principal.can_code:
                    await self.jobs.set(j["id"], "failed", actor="karspark",
                                        error={"message": "text requires an active coding-authorised key"})
                    continue
            authorised.append(j)
        queued = authorised
        demand = self._demand(queued)
        if demand.coding_waiting and self.state.current != self.coding_mode and not self.cfg.modes[self.state.current].sticky:
            times = [w.item.enqueued for w in self.text_waiters if w.coding and not w.fut.done()]
            times += [j["enqueued"] for j in queued if self._is_coding_job(j)]
            first = min(times, default=now)
            if self.state.text_requested_at is None:
                self.state.text_requested_at = first
                self.log.scheduler_event("text_grace_start", seconds=self.cfg.sched.text_grace_s)
        else:
            self.state.text_requested_at = None
        d = policy.decide_mode(self.state, demand, now, self.coding_mode, self.cfg.sched.default_mode,
                               self.cfg.sched.coding_hold_s, self.cfg.sched.idle_return_s,
                               sticky=self.cfg.modes[self.state.current].sticky, text_grace_s=self.cfg.sched.text_grace_s)
        if d:
            if self.switch_error and self.switch_error["mode"] == d[0]:
                return
            self._begin_switch(*d)
            return
        await self._dispatch_media(queued, now)
        self._dispatch_text_jobs(queued)
        self._grant_text()

    def _model_mode_ok(self, model) -> bool:
        return self.cfg.engine_for(self.state.current, model) is not None

    def _modes_for(self, model) -> list[str]:
        return [m for m in self.cfg.mode_of_model(model) if m != self.coding_mode or model == self.cfg.modes[m].text]

    def _is_coding_job(self, job) -> bool:
        return job["kind"] == "text" and job["model"] in ("text", self.cfg.modes[self.coding_mode].text)

    def _demand(self, queued) -> policy.Demand:
        waiting: dict[str, list[int]] = {}
        now = self.clock()
        for j in queued:
            if j["model"] == "text":
                continue  # follows whatever mode is loaded
            p = policy.aged_class(self._item(j), now, self.cfg.sched.age_after_s)
            for m in self.cfg.mode_of_model(j["model"]):
                if m != self.coding_mode:
                    waiting.setdefault(m, []).append(p)
        coding_waiting = any(self._is_coding_job(j) for j in queued)
        for w in self.text_waiters:
            if w.coding and not w.fut.done():
                coding_waiting = True
        running_here = len(self.runs) + len(self.streams) + self.realtime
        return policy.Demand(waiting=waiting, running_here=running_here, coding_waiting=coding_waiting)

    def _item(self, j) -> Item:
        tier = self.cfg.tiers.get(j.get("_tier") or "", None)
        return Item(id=j["id"], key_id=j["key_id"], weight=j.get("_weight") or (tier.weight if tier else 1),
                    priority=j["priority"], enqueued=j["enqueued"], created=j["created"], model=j["model"],
                    engine=next((self.cfg.engine_for(m, j["model"]).id for m in self.cfg.mode_of_model(j["model"])), ""),
                    skipped=j["skipped"], preempted=j.get("paused_by") == "system")

    async def _weights(self, jobs):
        principals = {}
        for j in jobs:
            if "_weight" not in j:
                if j["key_id"] not in principals:
                    principals[j["key_id"]] = await self.keys.get(j["key_id"])
                p = principals[j["key_id"]]
                j["_weight"] = p.tier.weight if p else 1
                j["_can_preempt"] = bool(p and p.tier.preempt)

    # ---------------------------------------------------------------- media
    def _cache_engine(self):
        return next((r for r in self.cfg.recipes.values() if r.family_cache and self.cfg.mode_of_model(r.models[0])), None)

    def _media_plan(self, jobs, now, fair=None, loaded=None, since=None, last_used=None):
        cache = self._cache_engine()
        current = self.engines.engines[cache.id].loaded_model if cache else None
        return policy.plan_media([self._item(j) for j in jobs], now, self.cfg.sched.age_after_s,
                                 fair or self.fair_media, cache.id if cache else None,
                                 current if loaded is None else loaded,
                                 self.family_since if since is None else since,
                                 self.family_last_used if last_used is None else last_used,
                                 self.cfg.sched.family_settle_s, self.cfg.sched.family_min_stay_s,
                                 self.cfg.sched.family_max_wait_s)

    async def _dispatch_media(self, queued, now):
        mine = [j for j in queued if j["kind"] != "text" and self._model_mode_ok(j["model"])]
        await self._weights(mine)
        # A single reservation spans execution, loading, stopping and uncertain backends on all media engines.
        busy = [r for r in self.runs.values() if r.job["kind"] != "text"]
        if self.blocked_engines:
            return
        if busy:
            if mine:
                await self._maybe_preempt(busy[0], mine, now)
            return
        if not mine or self._too_hot(now):
            return
        # A failed idle engine needs explicit operator recovery; never loop through expensive reloads.
        eligible = [j for j in mine if self.engines.ready(self._item(j).engine)]
        plan = self._media_plan(eligible, now)
        self.family_wait_until = plan.wait_until
        if not plan.pick:
            return
        job = next(j for j in mine if j["id"] == plan.pick.item.id)
        principal = await self.keys.get(job["key_id"])
        if principal is None:
            await self.jobs.set(job["id"], "failed", actor="karspark", error={"message": "key revoked or tier retired"})
            return
        eng = self.cfg.recipes[plan.pick.item.engine]
        companions = self._fish_companions(job, eligible, eng, now)
        group = SpeechBatch() if companions else None
        for member in [job, *companions]:
            self.fair_media.charge(member["key_id"], member["_weight"])
        if eng.family_cache and policy.family(job["model"]):
            if self.engines.engines[eng.id].loaded_model != policy.family(job["model"]):
                self.family_since = now
            self.family_last_used = now
        if group is None:
            await self._start_run(job, eng, plan.pick.reason)
        else:
            for member in [job, *companions]:
                group.runs.append(await self._mark_running(member, eng, plan.pick.reason, group))
            for run in group.runs:
                run.task = asyncio.create_task(self._run_job(run, eng))

    def _fish_companions(self, job, waiting, eng, now):
        # A four-lane Fish decode is one exclusive media reservation. Do not
        # wait to fill it, cross key boundaries, or combine restored jobs.
        if eng.id != "fish-drama-3:speech" or eng.slots != 4 or job["attempts"]:
            return []
        ref = self._fish_signature(job)
        if ref is None:
            return []
        cls = policy.aged_class(self._item(job), now, self.cfg.sched.age_after_s)
        peers = []
        for j in waiting:
            if (j["id"] != job["id"] and j["kind"] == "speech" and j["model"] == job["model"]
                    and j["key_id"] == job["key_id"] and not j["attempts"]
                    and policy.aged_class(self._item(j), now, self.cfg.sched.age_after_s) == cls
                    and self._fish_signature(j) == ref):
                peers.append(j)
                if len(peers) == eng.slots - 1:
                    return peers
        return []

    def _fish_signature(self, job):
        ref = (job.get("inputs") or {}).get("voice")
        if not ref:
            return None
        # Files.resolve_input hard-links the same uploaded reference into each
        # job. Copies and independent uploads safely use the solo path.
        try:
            stat = (self.jobs.dir(job["id"]) / "in" / ref).stat()
        except OSError:
            return None
        p = job["params"]
        return (stat.st_dev, stat.st_ino, (p.get("voice_text") or "").strip(), bool(p.get("fp32_encoder")),
                *(default if p.get(k) is None else p[k] for k, default in
                  (("temperature", .7), ("top_p", 1.0), ("top_k", 0), ("epsilon_cutoff", .001))))

    def _too_hot(self, now) -> bool:
        """GB10 boxes power off with no log when a thermal zone spikes under minutes of full load (docs/lessons.md).
        Media waits to start until the hottest zone is below thermal.start_below_c."""
        t, limit = self.thermal(), self.cfg.sched.thermal_start_below_c
        if t is not None and t >= limit:
            if not self.thermal_hold:
                self.thermal_hold = {"since": now, "hottest_c": t, "resume_below_c": limit}
                self.log.scheduler_event("thermal_hold", hottest_c=t, resume_below_c=limit)
            self.thermal_hold["hottest_c"] = t
            return True
        if self.thermal_hold:
            self.log.scheduler_event("thermal_release", hottest_c=t, waited_s=round(now - self.thermal_hold["since"], 1))
            self.thermal_hold = None
        return False

    async def _thermal_pause(self):
        """A running media job pauses at its next step (progress kept, back in the queue first) when the hottest zone
        reaches thermal.pause_c; _too_hot then holds it until the box has cooled."""
        t = self.thermal()
        if t is None or t < self.cfg.sched.thermal_pause_c:
            return
        for run in list(self.runs.values()):
            if run.job["kind"] != "text" and not run.command:
                if self.cfg.recipes[run.engine].pause == "finish":
                    if not run.thermal_notified:
                        self.log.scheduler_event("thermal_drain", job=run.job["id"], hottest_c=t)
                        run.thermal_notified = True
                    continue
                self.log.scheduler_event("thermal_pause", job=run.job["id"], hottest_c=t)
                await self.command(run.job["id"], "thermal", actor="karspark",
                                   reason=f"paused to cool: hottest thermal zone {t:.0f} C (limit {self.cfg.sched.thermal_pause_c:.0f} C)")

    async def _maybe_preempt(self, run: Run, queued, now):
        if run.command or self.cfg.recipes[run.engine].pause == "finish":
            return
        p = policy.pick([self._item(j) for j in queued], now, self.cfg.sched.age_after_s, self.fair_media)
        head = next(j for j in queued if j["id"] == p.item.id)
        cls = policy.aged_class(p.item, now, self.cfg.sched.age_after_s)
        cur = await self.jobs.get(run.job["id"])
        if cur and policy.should_preempt(cur["priority"], cur["preemptions"], cls, head["_can_preempt"],
                                         self.cfg.sched.preempt_class, self.cfg.sched.max_preemptions):
            self.log.scheduler_event("preempt", victim=run.job["id"], by=head["id"], priority=cls)
            await self.command(run.job["id"], "preempt", actor="karspark",
                               reason=f"preempted by {head['id']} (P{cls}, {head['project']})")

    async def _start_run(self, job, eng: Recipe, reason):
        run = await self._mark_running(job, eng, reason)
        run.task = asyncio.create_task(self._run_job(run, eng))

    async def _mark_running(self, job, eng, reason, batch=None):
        now = self.clock()
        await self.jobs.set(job["id"], "running", actor="karspark", reason=reason, started=job["started"] or now,
                            attempts=job["attempts"] + 1, paused_by=None)
        run = Run(job={**job, "state": "running"}, engine=eng.id, started=now, batch=batch)
        self.runs[job["id"]] = run
        return run

    async def _run_job(self, run: Run, eng: Recipe):
        job = run.job
        try:
            result = await self.workers.run(job, eng, run)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            result = {"state": "failed", "error": {"message": f"worker error: {e!r}"}}
        # Never release the GPU merely because a worker lost its connection.
        if result["state"] in ("lost", "failed") and job["kind"] != "text" and not result.get("backend_stopped"):
            # A failed sibling eviction also leaves that sibling's GPU state uncertain.
            # Stop and verify every affected engine before releasing the global reservation.
            if run.batch is None:
                await self._recover_media(eng, result)
            else:
                if run.batch.recovery is None:
                    run.batch.recovery = asyncio.create_task(self._recover_media(eng, result))
                await asyncio.shield(run.batch.recovery)
        elapsed = self.clock() - run.started
        cur = await self.jobs.get(job["id"]) or job
        run_s = (cur.get("run_s") or 0) + elapsed
        st = result["state"]
        if st == "succeeded":
            k = f"{job['kind']}:{job['model']}"
            load = result.get("family_load_s")
            if load is not None:
                fam = result["family"]
                self.family_loads[fam] = round(load if fam not in self.family_loads else .7 * self.family_loads[fam] + .3 * load, 2)
            duration = max(.1, run_s - (load or 0))
            self.durations[k] = round(duration if k not in self.durations else 0.7 * self.durations[k] + 0.3 * duration, 1)
            await self.jobs.set(job["id"], "succeeded", actor="karspark", run_s=run_s, outputs=result.get("outputs"),
                                progress=result.get("progress"), data={"run_s": round(run_s, 1)})
            self.jobs.drop_checkpoints(job["id"])
        elif st == "paused":
            if run.command == "pause":
                await self.jobs.set(job["id"], "paused", actor=run.actor, reason=run.reason, run_s=run_s,
                                    paused_by="user", progress=result.get("progress"))
            else:  # preempt or mode switch: back in the queue, resumes first within its key
                extra = {"preemptions": cur["preemptions"] + 1} if run.command == "preempt" else {}
                await self.jobs.set(job["id"], "queued", actor=run.actor or "karspark", reason=run.reason, run_s=run_s,
                                    paused_by="system", enqueued=self.clock(), progress=result.get("progress"), **extra)
        elif st == "cancelled":
            await self.jobs.set(job["id"], "cancelled", actor=run.actor, reason=run.reason, run_s=run_s)
            self.jobs.purge(job["id"])
        elif st == "lost":  # engine crashed or restarted mid-job: retry from checkpoint
            if cur["attempts"] >= 3:
                await self.jobs.set(job["id"], "failed", actor="karspark", run_s=run_s,
                                    error={"message": "engine failed 3 times running this job"})
            else:
                await self.jobs.set(job["id"], "queued", actor="karspark", reason=result.get("error", "engine lost"),
                                    run_s=run_s, paused_by="system", enqueued=self.clock())
        else:
            extra = {"progress": result["progress"]} if result.get("progress") else {}
            await self.jobs.set(job["id"], "failed", actor="karspark", run_s=run_s, error=result.get("error"), **extra)
        if eng.family_cache and policy.family(job["model"]):
            self.family_last_used = self.clock()
        self.runs.pop(job["id"], None)
        await self.workers.notify(await self.jobs.get(job["id"]))
        self.poke()

    async def _recover_media(self, eng, result):
        affected = set(result.get("unconfirmed_engines", ())) | {eng.id}
        self.blocked_engines.update(affected)
        try:
            for rid in sorted(affected):
                await self.engines.stop(rid)
                if await self.engines.runner.running(self.cfg.recipes[rid]):
                    raise EngineError(f"backend {rid} still running after stop")
                self.blocked_engines.discard(rid)
            await self.engines.ensure(list(self.cfg.modes[self.state.current].engines))
        except Exception as exc:
            self.log.scheduler_event("gpu_reservation_blocked", engine=eng.id, error=str(exc))

    async def command(self, job_id, cmd, actor, reason=None):
        """pause | preempt | cancel | switch a running job (the worker carries it out at a safe point)."""
        run = self.runs.get(job_id)
        if not run:
            return False
        if cmd in ("switch", "preempt", "thermal") and self.cfg.recipes[run.engine].pause == "finish":
            return True  # finish-only engines drain naturally; do not turn a finished Fish chunk into a paused job
        if run.command == "cancel":
            return True
        run.command, run.actor, run.reason, run.command_t = cmd, actor, reason, self.clock()
        state = {"pause": "pausing", "cancel": "cancelling"}.get(cmd, "preempting")
        await self.jobs.set(job_id, state, actor=actor, reason=reason)
        await self.workers.signal(run)
        return True

    async def _timeouts(self, now):
        for run in list(self.runs.values()):
            if run.job["id"] not in self.runs:
                continue
            if not run.engine:  # durable text waiting for a slot has accumulated no running time
                continue
            j = await self.jobs.get(run.job["id"])
            if j and run.command == "cancel" and now - run.command_t > CANCEL_FORCE_S:
                if run.batch is not None:
                    live = [r for r in run.batch.runs if r.job["id"] in self.runs]
                    if all(r.command == "cancel" and now - r.command_t > CANCEL_FORCE_S for r in live):
                        await self._force_cancel_fish_batch(run.batch, live)
                    continue
                # The engine must be confirmed stopped before the reservation can be released.
                self.blocked_engines.add(run.engine)
                await self.engines.stop(run.engine)
                if await self.engines.runner.running(self.cfg.recipes[run.engine]):
                    continue
                self.blocked_engines.discard(run.engine)
                if run.task:
                    run.task.cancel()
                if run.task:
                    await asyncio.gather(run.task, return_exceptions=True)
                self.runs.pop(j["id"], None)
                await self.engines.ensure(list(self.cfg.modes[self.state.current].engines))
                await self.jobs.set(j["id"], "cancelled", actor=run.actor or "karspark",
                                    reason=f"{run.reason or 'cancelled'}; forced after {CANCEL_FORCE_S}s without engine confirmation")
                self.jobs.purge(j["id"])
                await self.workers.notify(await self.jobs.get(j["id"]))
                continue
            if not j or run.command:
                continue
            limit = self.cfg.sched.job_timeout_s.get(j["kind"], 3600)
            if (j["run_s"] or 0) + (now - run.started) > limit:
                await self.command(j["id"], "cancel", actor="karspark", reason=f"timed out after {limit}s")
                run.reason = f"timed out after {limit}s"

    async def _force_cancel_fish_batch(self, batch, runs):
        """A lane must never force-stop Fish while an uncancelled peer needs it."""
        engine = runs[0].engine
        self.blocked_engines.add(engine)
        # Keep the GPU reservation while silencing pollers and confirming a
        # stop. No consumer should publish a stale result or start recovery.
        tasks = {r.task for r in runs if r.task}
        tasks.update(t for t in (batch.task, batch.recovery) if t)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.engines.stop(engine)
        if await self.engines.runner.running(self.cfg.recipes[engine]):
            return
        for run in runs:
            jid = run.job["id"]
            self.runs.pop(jid, None)
            await self.jobs.set(jid, "cancelled", actor=run.actor,
                                reason="all Fish lanes cancelled; engine stop confirmed")
            self.jobs.purge(jid)
            await self.workers.notify(await self.jobs.get(jid))
        self.blocked_engines.discard(engine)
        await self.engines.ensure(list(self.cfg.modes[self.state.current].engines))

    # ---------------------------------------------------------------- text
    async def withdraw_text_job(self, job_id):
        """Cancel a durable job's pending slot lease before user pause/cancel publishes its new state."""
        run = self.runs.get(job_id)
        if run and not run.engine and run.job["kind"] == "text":
            run.task.cancel()
            await asyncio.gather(run.task, return_exceptions=True)
            self.runs.pop(job_id, None)
            return True
        return False

    def resolve_text_model(self, principal, model: str) -> tuple[str, bool]:
        """Returns (model, is_coding). Raises JobError for unknown or forbidden models."""
        model = model or "text"
        if model == "text":
            model = self.cfg.modes[self.coding_mode].text
        modes = self.cfg.mode_of_model(model)
        if not modes or not any(self.cfg.recipes[r].kind == "text" for r in self.cfg.model_index.get(model, [])):
            raise JobError(f"unknown text model {model!r}; see GET /v1/models", 404)
        coding = self.coding_mode in modes and len(modes) == 1
        if not principal.can_code:
            raise JobError(f"{model} requires an owner or coding-authorised key", 403)
        if not coding and not self._model_mode_ok(model):
            raise JobError(f"owner must select mode {modes[0]!r} before requesting {model}", 409)
        return model, coding

    async def acquire_text(self, principal, model, priority, stream_id, coding=False) -> tuple[Recipe, Stream]:
        """Wait (in policy order) for a slot on the engine serving `model` in the current mode.
        Cancelling the wait (client gone) is safe. Pair with release_text()."""
        now = self.clock()
        if self.switch_error and self.switch_error["mode"] in self.cfg.mode_of_model(model):
            raise JobError("text engine failed to load; owner must retry POST /v1/mode", 503)
        if coding:
            priority = 0
        self.state.last_activity = now
        item = Item(id=stream_id, key_id=principal.key_id, weight=principal.tier.weight, priority=priority,
                    enqueued=now, created=now, model=model)
        if (coding and self.state.current != self.coding_mode and self.state.text_requested_at is None
                and not self.cfg.modes[self.state.current].sticky):
            self.state.text_requested_at = now
        w = TextWaiter(item, model, coding, asyncio.get_running_loop().create_future(), principal.name)
        self.text_waiters.append(w)
        self.poke()
        try:
            eng: Recipe = await w.fut   # the slot is counted in text_active when granted
        except asyncio.CancelledError:
            if w.fut.done() and not w.fut.cancelled():
                self.text_active[w.fut.result().id] -= 1
                self.poke()
            raise
        finally:
            if w in self.text_waiters:
                self.text_waiters.remove(w)
            self.poke()
        s = Stream(stream_id, principal.name, model, eng.id, priority, self.clock(), coding=coding)
        self.streams[stream_id] = s
        return eng, s

    def release_text(self, s: Stream):
        if self.streams.pop(s.id, None) is None:
            return
        self.text_active[s.engine] -= 1
        if s.coding:
            self.state.last_coding = self.clock()
        self.state.last_activity = self.clock()
        self.poke()

    @contextlib.asynccontextmanager
    async def text_slot(self, principal, model, priority, stream_id, coding=False):
        eng, s = await self.acquire_text(principal, model, priority, stream_id, coding)
        try:
            yield eng, s
        finally:
            self.release_text(s)

    def _text_engine(self, model) -> Recipe | None:
        mode = self.cfg.modes[self.state.current]
        name = mode.text if model == "text" else model
        if not name:
            return None
        eng = self.cfg.engine_for(mode.name, name)
        return eng if eng and self.engines.ready(eng.id) else None

    def _grant_text(self):
        if self.switching or not self.text_waiters:
            return
        now = self.clock()
        by_engine: dict[str, list[TextWaiter]] = {}
        for w in self.text_waiters:
            if w.fut.done():
                continue
            eng = self._text_engine(w.model)
            if eng:
                by_engine.setdefault(eng.id, []).append(w)
        for rid, ws in by_engine.items():
            eng = self.cfg.recipes[rid]
            fair = self.fair_text.setdefault(rid, FairShare())
            while ws and self.text_active.get(rid, 0) < eng.slots:
                p = policy.pick([w.item for w in ws], now, self.cfg.sched.age_after_s, fair)
                w = next(x for x in ws if x.item is p.item)
                ws.remove(w)
                fair.charge(w.item.key_id, w.item.weight)
                self.text_active[rid] = self.text_active.get(rid, 0) + 1
                w.fut.set_result(eng)

    def _dispatch_text_jobs(self, queued):
        for j in queued:
            if j["kind"] == "text" and j["id"] not in self.runs and (j["model"] == "text" or self._model_mode_ok(j["model"])):
                run = Run(job=j, engine="", started=self.clock())
                self.runs[j["id"]] = run
                run.task = asyncio.create_task(self._run_text_job(run))

    def _text_job_args(self, principal, j):
        model, coding = self.resolve_text_model(principal, j["model"])
        return model, j["priority"], j["id"], coding

    async def _run_text_job(self, run: Run):
        """Async text job: waits for a text slot like any request, then runs; pausable (keeps partial text)."""
        j = run.job
        p = await self.keys.get(j["key_id"])
        if p is None:
            self.runs.pop(j["id"], None)
            await self.jobs.set(j["id"], "failed", actor="karspark", error={"message": "key revoked"})
            return
        try:
            async with self.text_slot(p, *self._text_job_args(p, j)) as (eng, _s):
                await self.jobs.set(j["id"], "running", actor="karspark", reason=f"slot on {eng.id}",
                                    started=j["started"] or self.clock(), attempts=j["attempts"] + 1, paused_by=None)
                run.engine, run.started = eng.id, self.clock()
                run.job = {**j, "state": "running"}
                self.runs[j["id"]] = run
                await self._run_job(run, eng)
        except JobError as exc:
            self.runs.pop(j["id"], None)
            await self.jobs.set(j["id"], "failed", actor="karspark", error={"message": str(exc)})
        except asyncio.CancelledError:
            self.runs.pop(j["id"], None)
            raise

    # ---------------------------------------------------------------- modes
    async def request_mode(self, principal, mode, hold_minutes=None, priority=None) -> dict:
        if mode not in self.cfg.modes:
            raise JobError(f"unknown mode {mode!r}; modes: {', '.join(self.cfg.modes)}", 404)
        if not principal.is_owner and (self.cfg.modes[mode].sticky or self.cfg.modes[self.state.current].sticky
                                       or (self.switching and self.cfg.modes[self.switching].sticky)):
            raise JobError("only the owner can change to or from a manual mode", 403)
        if self.cfg.modes[mode].coding and not principal.can_code:
            raise JobError("only coding-authorised keys can enter text mode", 403)
        now = self.clock()
        immediate = principal.tier.mode_change == "immediate"
        if immediate:
            self.switch_error = None
        prio = principal.effective_priority(priority)
        if hold_minutes:
            hold_minutes = max(0, min(float(hold_minutes), 24 * 60))
        if mode == self.state.current and not self.switching:
            if immediate and not all(self.engines.ready(rid) for rid in self.cfg.modes[mode].engines):
                self._begin_switch(mode, "explicit engine recovery")
                return {"status": "switching", "mode": mode}
            if hold_minutes and (immediate or mode != self.coding_mode):
                self.state.pinned_until = now + hold_minutes * 60
            self.state.pending = None
            return {"status": "active", "mode": mode}
        self.state.pending = {"mode": mode, "key_id": principal.key_id, "project": principal.name,
                              "immediate": immediate, "priority": prio, "t": now,
                              "hold_minutes": hold_minutes}
        self.log.scheduler_event("mode_request", mode=mode, project=principal.name, immediate=immediate)
        self.poke()
        await asyncio.sleep(0)
        await self.tick()
        if self.switching == mode or self.state.current == mode:
            return {"status": "switching", "mode": mode, "eta_s": self.switch_costs.get(mode)}
        return {"status": "pending", "mode": mode, "retry_after": self._hold_left(now),
                "reason": self._pending_reason(now)}

    def _hold_left(self, now):
        left = 0
        if self.state.current == self.coding_mode:
            left = max(left, self.cfg.sched.coding_hold_s - (now - self.state.last_coding))
        left = max(left, self.state.pinned_until - now)
        return int(left) if left > 0 else 5

    def _pending_reason(self, now):
        if self.state.current == self.coding_mode and now - self.state.last_coding < self.cfg.sched.coding_hold_s:
            return "text hold"
        if now < self.state.pinned_until:
            return "mode pinned"
        return "waiting for running work in the current mode"

    def _begin_switch(self, target, reason):
        if self.switching:
            return
        self.switching, self.switch_reason = target, reason
        self.switch_task = asyncio.create_task(self._switch(target, reason))

    async def _switch(self, target, reason):
        t0 = self.clock()
        src = self.state.current
        self.log.scheduler_event("mode_switch_start", src=src, dst=target, reason=reason)
        self.bus.publish("status", {"switching": target})
        keep = set(self.cfg.modes[target].engines)
        try:
            # 1. running media jobs on engines that go away pause at their next step (progress kept)
            for run in list(self.runs.values()):
                if run.engine and run.engine not in keep and not run.command:
                    await self.command(run.job["id"], "switch", actor="karspark", reason=f"mode switch to {target}")
            # No fixed timeout may discard a finish-only chunk or a slow checkpoint boundary.
            while any(r.engine and r.engine not in keep for r in self.runs.values()):
                await asyncio.sleep(0.1)
            # 2. text streams on those engines and live realtime voice sessions get a grace period
            src_mode = self.cfg.modes.get(src)
            voice_kept = bool(src_mode) and set(src_mode.engines) <= keep
            await self._wait(lambda: not any(s.engine not in keep for s in self.streams.values())
                             and (voice_kept or not self.realtime),
                             self.cfg.sched.stream_grace_s)
            for run in list(self.runs.values()):  # still stuck: the engine stop ends them; they resume later
                if run.engine and run.engine not in keep and run.task:
                    run.task.cancel()
                    self.runs.pop(run.job["id"], None)
                    await self.jobs.set(run.job["id"], "queued", actor="karspark", reason="engine stopped for mode switch",
                                        paused_by="system", enqueued=self.clock())
            # 3. engines
            try:
                for rid in list(self.blocked_engines):
                    await self.engines.stop(rid)
                    self.blocked_engines.discard(rid)  # EngineManager verifies termination
                await self.engines.ensure(list(self.cfg.modes[target].engines))
            except EngineError as e:
                self.log.scheduler_event("engine_failed", mode=target, error=str(e)[:2000])
                # one retry for each failed engine, then leave it failed and visible in /v1/status
                old_alive = [rid for rid, eng in self.engines.engines.items()
                             if rid not in keep and await self.engines.runner.running(eng.recipe)]
                if old_alive:
                    self.blocked_engines.update(old_alive)
                else:
                    for rid in self.cfg.modes[target].engines:
                        if not self.engines.ready(rid):
                            with contextlib.suppress(EngineError):
                                await self.engines.restart(rid)
                                self.blocked_engines.discard(rid)
            if self.blocked_engines or not all(self.engines.ready(rid) for rid in keep):
                self.log.scheduler_event("mode_switch_failed", src=src, dst=target)
                self.switch_error = {"mode": target, "message": "engine failed to load; explicit owner retry required"}
                for w in self.text_waiters:
                    if target in self.cfg.mode_of_model(w.model) and not w.fut.done():
                        w.fut.set_exception(JobError(self.switch_error["message"], 503))
                for j in await self.jobs.waiting():
                    if j["kind"] == "text" and (target in self.cfg.mode_of_model(j["model"])
                                               or target == self.coding_mode and self._is_coding_job(j)):
                        await self.jobs.set(j["id"], "failed", actor="karspark", error={"message": self.switch_error["message"]})
                return
            self.blocked_engines.clear()
            now = self.clock()
            self.state.current, self.state.since = target, now
            if self.state.pending and self.state.pending["mode"] == target:
                hm = self.state.pending.get("hold_minutes")
                if hm:
                    self.state.pinned_until = now + hm * 60
                self.state.pending = None
            if self.cfg.modes[target].coding:
                self.state.last_coding = now
            self.state.last_activity = now
            self.state.text_requested_at = None
            self.family_since = self.family_last_used = now
            cost = round(now - t0, 1)
            if src != target:  # a startup re-ensure of the same mode isn't what a real switch costs
                self.switch_costs[target] = cost
            self.log.scheduler_event("mode_switch_done", src=src, dst=target, reason=reason, seconds=cost,
                                     engines=self.engines.view())
        finally:
            self.switching = self.switch_reason = None
            await self._persist()
            self.bus.publish("status", {"mode": self.state.current})
            self.poke()

    async def _wait(self, cond, timeout):
        t = 0.0
        while not cond() and t < timeout:
            await asyncio.sleep(0.5)
            t += 0.5

    # ---------------------------------------------------------------- views
    async def queue_view(self, engine=None):
        """Simulate the very same policy used for dispatch, on one global media timeline."""
        now = self.clock()
        queued = await self.jobs.waiting()
        await self._weights(queued)
        media = [j for j in queued if j["kind"] != "text"]
        text = [j for j in queued if j["kind"] == "text"]
        cache = self._cache_engine()
        loaded = self.engines.engines[cache.id].loaded_model if cache else None
        since, last_used = self.family_since, self.family_last_used
        fair = FairShare(dict(self.fair_media.vt), self.fair_media.now_vt)
        cursor, known = now, True
        mode_block = self.state.current == self.coding_mode or self.cfg.modes[self.state.current].sticky or bool(self.switching)
        if mode_block:
            # Active text and open synchronous requests have no bounded remaining generation time.
            known = not self.streams and not text and not self.text_waiters and not self.switching
            cursor += self._hold_left(now)
            switch = self.switch_costs.get("content")
            known = known and switch is not None
            cursor += switch or 0
            loaded = None
        for run in self.runs.values():
            if run.job["kind"] != "text":
                duration = self.durations.get(f"{run.job['kind']}:{run.job['model']}")
                known = known and duration is not None
                cursor += max(0, (duration or 0) - (now - run.started))
        out = []
        while media:
            available = media if mode_block else [j for j in media if self.engines.ready(self._item(j).engine)]
            available = available or media
            plan = self._media_plan(available, cursor, fair, loaded or "", since, last_used)
            settled = False
            if plan.pick is None and plan.wait_until is not None:
                cursor = max(cursor, plan.wait_until)
                settled = True
                plan = self._media_plan(available, cursor, fair, loaded or "", since, last_used)
            if not plan.pick:
                break
            it = plan.pick.item
            j = next(j for j in media if j["id"] == it.id)
            media.remove(j)
            required = self.cfg.mode_of_model(j["model"])
            rid = it.engine
            reason = {"code": "gpu", "message": "waiting for the shared media GPU slot"}
            if mode_block:
                reason = {"code": "mode", "message": "waiting for content mode after text", "mode": "content"}
            elif self.blocked_engines:
                reason = {"code": "recovery", "message": "waiting for backend stop confirmation"}
                known = False
            elif self.thermal_hold:
                reason = {"code": "thermal", "message": "waiting for the box to cool"}
                known = False
            elif rid and not self.engines.ready(rid):
                reason = {"code": "engine", "message": "waiting for engine readiness", "engine": rid}
                known = False
            elif settled or (cache and rid == cache.id and policy.family(j["model"]) not in (None, loaded)):
                reason = {"code": "family", "message": "waiting for model family", "family": policy.family(j["model"])}
            grace_at = self.state.text_requested_at
            if not mode_block and grace_at is not None and cursor >= grace_at + self.cfg.sched.text_grace_s:
                reason = {"code": "text", "message": "waiting for the pending text session and content return"}
                known = False
            fam = policy.family(j["model"])
            out.append({"engine": rid, "position": len(out) + 1, "job_id": j["id"], "project": j["project"],
                        "kind": j["kind"], "model": j["model"], "priority": policy.aged_class(it, now, self.cfg.sched.age_after_s),
                        "waited_s": round(now - j["enqueued"]), "why": plan.pick.reason,
                        "required_mode": required[0] if required else None, "family": fam,
                        "waiting_for": reason, "eta_s": round(cursor - now) if known else None})
            fair.charge(it.key_id, it.weight)
            # Start ETA includes a model-family load only once measured; otherwise it is unknown.
            if cache and rid == cache.id and fam and fam != loaded:
                load = self.family_loads.get(fam)
                if load is None:
                    out[-1]["eta_s"] = None
                    known = False
                else:
                    cursor += load
                    out[-1]["eta_s"] = round(cursor - now) if known else None
                loaded, since = fam, cursor
            duration = self.durations.get(f"{j['kind']}:{j['model']}")
            known = known and duration is not None
            cursor += duration or 0
            if cache and rid == cache.id and fam:
                last_used = cursor
        text_items = [self._item(j) for j in text]
        existing = {it.id for it in text_items}
        text_items += [w.item for w in self.text_waiters if w.item.id not in existing and not w.fut.cancelled()]
        for pos, it in enumerate(policy.order(text_items, now, self.cfg.sched.age_after_s, self.fair_text.get(
                next(iter(self.fair_text), ""), FairShare()))):
            modes = self.cfg.mode_of_model(it.model)
            required = self.state.current if self.state.current in modes else (modes[0] if modes else self.coding_mode)
            delay = 0
            reason = {"code": "slot", "message": "waiting for a text slot"}
            eta = None
            if required != self.state.current and (self.cfg.modes[required].sticky or self.cfg.modes[self.state.current].sticky):
                reason = {"code": "mode", "message": f"waiting for the owner to select mode {required}", "mode": required}
            elif required == self.coding_mode and self.state.current != self.coding_mode:
                first = self.state.text_requested_at if self.state.text_requested_at is not None else min(i.enqueued for i in text_items)
                delay = max(0, first + self.cfg.sched.text_grace_s - now)
                reason = {"code": "text_grace", "message": "waiting for text grace and DeepSeek V4.1 Flash loading", "remaining_s": round(delay)}
                load = self.switch_costs.get(self.coding_mode)
                if load is not None and not self.runs and pos == 0 and not self.switching:
                    eta = round(delay + load)
            elif not self.streams and pos == 0:
                eta = 0
            out.append({"engine": self._item(next(j for j in text if j["id"] == it.id)).engine if it.id in existing else "text",
                        "position": pos + 1, "job_id": it.id if it.id in existing else None,
                        "stream": None if it.id in existing else it.id,
                        "project": next((j["project"] for j in text if j["id"] == it.id), next((w.project for w in self.text_waiters if w.item.id == it.id), "")),
                        "kind": "text" if it.id in existing else "text-request", "model": it.model,
                        "priority": policy.aged_class(it, now, self.cfg.sched.age_after_s), "waited_s": round(now - it.enqueued),
                        "why": reason["message"], "required_mode": required, "family": None,
                        "waiting_for": reason, "eta_s": eta})
        return [r for r in out if not engine or r["engine"] == engine]

    def mode_view(self):
        now = self.clock()
        st = self.state
        hold = None
        if st.current == self.coding_mode:
            left = self.cfg.sched.coding_hold_s - (now - st.last_coding)
            hold = {"kind": "text", "ends_in_s": int(left)} if left > 0 else None
        if now < st.pinned_until:
            hold = {"kind": "pin", "ends_in_s": int(st.pinned_until - now)}
        return {"current": st.current, "since": st.since, "switching": self.switching, "switch_reason": self.switch_reason,
                "hold": hold, "pending": st.pending and {k: v for k, v in st.pending.items() if k != "key_id"},
                "default": self.cfg.sched.default_mode, "text_model": self.cfg.modes[st.current].text,
                "switch_costs_s": self.switch_costs, "thermal_hold": self.thermal_hold,
                "text_grace": ({"requested_at": st.text_requested_at,
                                "switch_at": st.text_requested_at + self.cfg.sched.text_grace_s,
                                "remaining_s": max(0, round(st.text_requested_at + self.cfg.sched.text_grace_s - now))}
                               if st.text_requested_at is not None and st.current != self.coding_mode else None),
                "family_settle_remaining_s": max(0, round((self.family_wait_until or now) - now)),
                "gpu_blocked_engines": sorted(self.blocked_engines),
                "switch_error": self.switch_error,
                "idle_return_in_s": None if self.runs or self.streams or self.realtime
                or st.current == self.cfg.sched.default_mode or self.cfg.modes[st.current].sticky
                else max(0, int(self.cfg.sched.idle_return_s - (now - st.last_activity)))}

    def streams_view(self, principal=None):
        return [{"id": s.id, "project": s.project, "model": s.model, "engine": s.engine, "priority": s.priority,
                 "running_s": round(self.clock() - s.started, 1), "tokens": s.tokens}
                for s in self.streams.values() if principal is None or principal.is_owner or s.project == principal.name]
