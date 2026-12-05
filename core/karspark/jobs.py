"""Jobs: one unit of async work (an image, a video, an upscale, a long text), owned by the key that made it.

States (docs/api.md):
  queued -> running -> succeeded | failed
  running -> pausing -> paused            (user pause: checkpoint saved, slot freed; resume -> queued)
  running -> preempting -> queued         (system pause for urgent work or a mode switch: resumes first)
  queued -> paused (user) / any non-final -> cancelling -> cancelled
"""
from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
import uuid
from pathlib import Path

from .db import DB

FINAL = ("succeeded", "failed", "cancelled")
ACTIVE = ("running", "pausing", "preempting", "cancelling")
log = logging.getLogger(__name__)


class JobError(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def new_id(prefix="job"):
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class JobStore:
    def __init__(self, db: DB, log, data_dir: Path, clock=time.time):
        self.db, self.log, self.data, self.clock = db, log, data_dir, clock
        self.last_created = 0.0

    def dir(self, job_id) -> Path:
        return self.data / "jobs" / job_id

    async def by_idem(self, principal, idem_key):
        if not idem_key:
            return None
        return await self.db.one("SELECT * FROM jobs WHERE key_id = ? AND idem_key = ?", (principal.key_id, idem_key))

    def prepare(self, principal, kind, model, params, priority_req, inputs=None, idem_key=None,
                     webhook=None, request_id=None, job_id=None) -> dict:
        now = self.clock()
        self.last_created = max(now, self.last_created + .000001)
        job = {"id": job_id or new_id(), "key_id": principal.key_id, "project": principal.name, "kind": kind, "model": model,
               "params": params, "inputs": inputs or {}, "priority_req": priority_req,
               "priority": principal.effective_priority(priority_req), "state": "queued", "created": self.last_created,
               "enqueued": now, "idem_key": idem_key, "webhook": webhook, "request_id": request_id}
        (self.dir(job["id"]) / "in").mkdir(parents=True, exist_ok=True)
        return job

    async def publish(self, rows, manifest=None):
        # Once publication starts, a dropped submit connection must not cancel halfway through commit.
        transaction = asyncio.create_task(self.db.publish_jobs(rows, manifest))
        try:
            await asyncio.shield(transaction)
        except asyncio.CancelledError:
            await transaction
        for job in rows:
            self.log.job_event(job["id"], "queued", actor=job["project"], reason="created",
                               data={"kind": job["kind"], "model": job["model"], "priority": job["priority"]})

    async def create(self, *args, **kwargs):
        job = self.prepare(*args, **kwargs)
        await self.publish([job])
        return await self.get(job["id"])

    async def get(self, job_id) -> dict | None:
        return await self.db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    async def owned(self, principal, job_id) -> dict:
        j = await self.get(job_id)
        if not j or (j["key_id"] != principal.key_id and not principal.is_owner):
            raise JobError("no such job", 404)  # never reveal other projects' job ids
        return j

    async def list(self, key_id=None, state=None, kind=None, limit=50, before=None):
        where, args = [], []
        for col, v in (("key_id", key_id), ("kind", kind)):
            if v:
                where.append(f"{col} = ?")
                args.append(v)
        if state:
            states = state if isinstance(state, (list, tuple)) else [s for s in str(state).split(",") if s]
            where.append("state IN (%s)" % ",".join("?" * len(states)))
            args += states
        if before:
            where.append("created < ?")
            args.append(before)
        sql = "SELECT * FROM jobs" + (" WHERE " + " AND ".join(where) if where else "")
        return await self.db.all(sql + " ORDER BY created DESC LIMIT ?", (*args, min(int(limit), 500)))

    async def count_open(self, key_id):
        r = await self.db.one("SELECT COUNT(*) AS n FROM jobs WHERE key_id = ? AND state NOT IN "
                              "('succeeded','failed','cancelled')", (key_id,))
        return r["n"]

    async def waiting(self):
        return await self.db.all("SELECT * FROM jobs WHERE state = 'queued' ORDER BY created")

    async def active(self):
        return await self.db.all("SELECT * FROM jobs WHERE state IN ('running','pausing','preempting','cancelling')")

    async def set(self, job_id, state=None, actor=None, reason=None, data=None, **fields):
        if state:
            fields["state"] = state
            if state in FINAL:
                fields.setdefault("finished", self.clock())
        await self.db.update("jobs", "id", job_id, fields)
        if state:
            self.log.job_event(job_id, state, actor=actor, reason=reason, data=data)

    async def recover(self):
        """After a core restart: work that was running resumes from its checkpoints; cancels complete."""
        for j in await self.active():
            if j["state"] == "cancelling":
                await self.set(j["id"], "cancelled", actor="karspark", reason="core restarted while cancelling")
                self.purge(j["id"], keep_inputs=False)
            elif j["state"] == "pausing":
                await self.set(j["id"], "paused", actor="karspark", reason="core restarted; resume continues from checkpoint",
                               paused_by="user")
            else:
                await self.set(j["id"], "queued", actor="karspark", reason="core restarted; resumes from checkpoint",
                               paused_by="system", enqueued=self.clock())

    def purge(self, job_id, keep_inputs=True):
        d = self.dir(job_id)
        for sub in ("ckpt", "out") + (() if keep_inputs else ("in",)):
            shutil.rmtree(d / sub, ignore_errors=True)
        for f in ("PAUSE", "progress.json"):
            (d / f).unlink(missing_ok=True)

    def discard_unpublished(self, job_id):
        """Remove only a freshly staged job which was never published in SQLite."""
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    def drop_checkpoints(self, job_id):
        shutil.rmtree(self.dir(job_id) / "ckpt", ignore_errors=True)

    async def expire_artifacts(self, cutoff: float, now: float) -> dict[str, int]:
        rows = await self.db.all("SELECT id FROM jobs WHERE finished <= ? AND artifacts_expired_at IS NULL "
                                 "AND state IN ('succeeded','failed','cancelled') ORDER BY finished", (cutoff,))
        counts = {"jobs_expired": 0, "job_folders_removed": 0, "output_files_expired": 0, "errors": 0}
        for offset in range(0, len(rows), 100):
            batch = [row["id"] for row in rows[offset:offset + 100]]
            expired, removed = await asyncio.to_thread(self._remove_artifact_folders, batch)
            if expired:
                counts["output_files_expired"] += await self.db.record_artifact_expiry(expired, now)
            counts["jobs_expired"] += len(expired)
            counts["job_folders_removed"] += removed
            counts["errors"] += len(batch) - len(expired)
        return counts

    def _remove_artifact_folders(self, job_ids: list[str]) -> tuple[list[str], int]:
        expired = []
        removed = 0
        for jid in job_ids:
            if not re.fullmatch(r"job_[0-9a-f]{16}", jid):
                log.error("Invalid job ID in artifact cleanup; skipping")
                continue
            path = self.dir(jid)
            try:
                shutil.rmtree(path)
                removed += 1
            except FileNotFoundError:
                if path.exists():
                    log.warning("Job folder changed during artifact cleanup; retrying %s on the next sweep", jid)
                    continue
            except OSError:
                log.exception("Could not remove job artifacts for %s", jid)
                continue
            expired.append(jid)
        return expired, removed
