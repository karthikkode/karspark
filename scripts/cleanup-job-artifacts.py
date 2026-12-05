#!/usr/bin/env python3
"""Sweep finished job artifacts on a live core that predates native cleanup.

The default is a read-only plan. --apply uses the owner file API, then removes
finished job folders in a CPU-only container with no Docker socket or DB writes.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import threading
import time


def launch(apply):
    mode = "apply" if apply else "check"
    mount = "rw" if apply else "ro"
    source = "exec(" + repr(Path(__file__).read_text()) + ")"
    command = (
        "set -euo pipefail; "
        "image=$(docker --host unix:///var/run/docker.sock container inspect --format '{{.Image}}' karspark-core); "
        "sed -n 's/^KARSPARK_API_KEY=//p' \"$HOME/core/env\" | "
        "docker --host unix:///var/run/docker.sock run --rm --pull never --read-only "
        "--cap-drop ALL --security-opt no-new-privileges --network host --cpus 1 --memory 256m "
        "--name karspark-artifact-cleanup-once -i -v \"$HOME/data:/data:ro\" "
        f'-v "$HOME/data/jobs:/jobs:{mount}" --entrypoint python "$image" '
        + shlex.join(["-B", "-c", source, "--remote", mode])
    )
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "spark", command],
        check=False,
    ).returncode


if __name__ == "__main__" and sys.argv[1:] in ([], ["--apply"]):
    sys.exit(launch(sys.argv[1:] == ["--apply"]))
if len(sys.argv) != 3 or sys.argv[1] != "--remote" or sys.argv[2] not in ("check", "apply"):
    raise SystemExit("Usage: scripts/cleanup-job-artifacts.py [--apply]")

APPLY = sys.argv[2] == "apply"
JOBS = Path("/jobs")
OWNER_KEY = sys.stdin.readline().strip()
if not OWNER_KEY:
    raise SystemExit("Core owner key is unavailable")
local = threading.local()


def call(method, path):
    conn = getattr(local, "conn", None)
    if conn is None:
        conn = local.conn = HTTPConnection("127.0.0.1", 8080, timeout=12)
    conn.request(method, path, headers={"Authorization": "Bearer " + OWNER_KEY})
    response = conn.getresponse()
    return response.status, response.read()


status, response = call("GET", "/v1/status")
if status != 200 or json.loads(response).get("you", {}).get("tier") != "owner":
    raise SystemExit("Core did not authenticate an owner key")

status, _ = call("GET", "/admin/cleanup")
if status == 405:
    print(json.dumps({"native_cleanup": True}), flush=True)
    sys.exit(0)
if status != 404:
    raise SystemExit(f"Could not verify the live cleanup route: HTTP {status}")

cutoff = time.time() - 48 * 3600
db = sqlite3.connect("file:/data/karspark.db?mode=ro", uri=True, timeout=5)
db.execute("PRAGMA query_only = ON")
db.execute("BEGIN")
jobs = {row[0]: [] for row in db.execute(
    "SELECT id FROM jobs WHERE state IN ('succeeded','failed','cancelled') AND finished <= ?", (cutoff,))}
rejected = set()
for fid, jid, path in db.execute("SELECT id, job_id, path FROM files WHERE job_id IS NOT NULL"):
    if jid not in jobs:
        continue
    parts = PurePosixPath(path).parts
    if (not re.fullmatch(r"file_[0-9a-f]{16}", fid) or parts[:2] != ("jobs", jid)
            or len(parts) < 3 or ".." in parts
            or not JOBS.joinpath(*parts[1:-1]).resolve().is_relative_to(JOBS / jid)):
        rejected.add(jid)
    else:
        jobs[jid].append(fid)
db.close()
rejected.update(jid for jid in jobs if not re.fullmatch(r"job_[0-9a-f]{16}", jid))
rejected.update(jid for jid in jobs if jid not in rejected and (JOBS / jid).is_symlink())
if rejected:
    raise SystemExit(f"Stopped: {len(rejected)} jobs have unexpected artifact paths")
jobs = {jid: ids for jid, ids in jobs.items() if ids or (JOBS / jid).is_dir()}
plan = {
    "finished_before_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
    "jobs": len(jobs),
    "job_folders": sum((JOBS / x).is_dir() for x in jobs),
    "output_file_records": sum(map(len, jobs.values())),
}
print(json.dumps({"plan": plan}), flush=True)
if not APPLY:
    sys.exit(0)


def remove_job(item):
    jid, fids = item
    counts = collections.Counter()
    for fid in fids:
        for attempt in range(3):
            try:
                status, body = call("DELETE", "/v1/files/" + fid)
                if status == 200 and json.loads(body).get("deleted") is True:
                    counts["output_files_deleted"] += 1
                    break
                if status == 404:
                    counts["output_files_already_absent"] += 1
                    break
                if status in (401, 403):
                    raise RuntimeError(f"Core DELETE authorization changed: {status}")
                if status < 500 and status != 429:
                    counts[f"unexpected_status_{status}"] += 1
                    counts["errors"] += 1
                    return counts
            except (OSError, HTTPException):
                if getattr(local, "conn", None):
                    local.conn.close()
                    local.conn = None
            time.sleep(0.1 * (2 ** attempt))
        else:
            counts["errors"] += 1
            return counts
        time.sleep(0.015)
    path = JOBS / jid
    try:
        shutil.rmtree(path)
        counts["job_folders_removed"] += 1
    except FileNotFoundError:
        if path.exists():
            counts["errors"] += 1
    except OSError:
        counts["errors"] += 1
    return counts


available_before = os.statvfs(JOBS)
totals = collections.Counter()
with ThreadPoolExecutor(max_workers=4) as pool:
    iterator = iter(jobs.items())
    while batch := list(islice(iterator, 200)):
        for counts in pool.map(remove_job, batch):
            totals.update(counts)
        totals["jobs_processed"] += len(batch)
        if totals["jobs_processed"] % 4000 == 0:
            print(json.dumps({"progress": totals}), flush=True)
available_after = os.statvfs(JOBS)
totals["free_bytes_delta"] = (available_after.f_bavail * available_after.f_frsize
                              - available_before.f_bavail * available_before.f_frsize)
print(json.dumps({"result": totals}), flush=True)
sys.exit(1 if totals["errors"] else 0)
