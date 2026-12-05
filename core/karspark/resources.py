"""Resource samples every 10 s (memory, GPU utilisation, temperature, power) for /v1/status and logs.db,
plus hourly maintenance: expired files, finished job folders, log retention."""
from __future__ import annotations

import asyncio
import glob
import logging
import time

from .engines import mem_available_gib

log = logging.getLogger(__name__)


THERMAL_ZONES = "/sys/class/thermal/thermal_zone*/temp"


def hottest_c(pattern=THERMAL_ZONES) -> float | None:
    """The hottest ACPI thermal zone in deg C. This is what the GB10's power-off protection reacts to; nvidia-smi's GPU
    temperature reads 8-15 C lower under load (docs/lessons.md). A sysfs read, cheap enough for every tick."""
    temps = []
    for path in glob.glob(pattern):
        try:
            with open(path) as f:
                temps.append(int(f.read().strip()) / 1000)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


class Resources:
    def __init__(self, log, interval=10):
        self.log, self.interval = log, interval
        self.latest: dict = {}

    async def sample(self):
        s = {}
        try:
            with open("/proc/meminfo") as f:
                m = {line.split(":")[0]: int(line.split()[1]) for line in f}
            s["mem_total_gib"] = round(m["MemTotal"] / 1048576, 1)
            s["mem_avail_gib"] = round(mem_available_gib(), 1)
            s["mem_used_gib"] = round(s["mem_total_gib"] - s["mem_avail_gib"], 1)
        except (OSError, KeyError, ValueError):
            pass
        if shutil.which("nvidia-smi"):
            try:
                p = await asyncio.create_subprocess_exec(
                    "nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                out, _ = await asyncio.wait_for(p.communicate(), 10)
                parts = [x.strip() for x in out.decode().splitlines()[0].split(",")]
                for key, v in zip(("gpu_util", "gpu_temp", "gpu_power_w"), parts):
                    try:
                        s[key] = float(v)
                    except ValueError:
                        pass
            except (asyncio.TimeoutError, OSError, IndexError):
                pass
        therm = hottest_c()
        if therm is not None:
            s["therm_c"] = therm
        s["t"] = time.time()
        self.latest = s
        self.log.sample(**s)
        return s

    async def run(self):
        while True:
            try:
                await self.sample()
            except Exception as e:
                print(f"[resources] {e!r}", flush=True)
            await asyncio.sleep(self.interval)


class ArtifactCleanup:
    """One sweep at a time, whether started by maintenance or by the owner."""

    def __init__(self, k):
        self.k = k
        self.lock = asyncio.Lock()

    async def run(self, trigger: str) -> dict:
        k = self.k
        async with self.lock:
            now = k.clock()
            cutoff = now - k.cfg.sched.job_artifact_days * 86400
            counts = await k.jobs.expire_artifacts(cutoff, now)
            counts["uploads_expired"] = 0
            for upload in await k.files.expired_uploads():
                try:
                    await k.files.delete(upload)
                except OSError:
                    log.exception("Could not remove expired upload %s", upload["id"])
                    counts["errors"] += 1
                else:
                    counts["uploads_expired"] += 1
            k.log.scheduler_event("artifact_cleanup", trigger=trigger, cutoff=cutoff, **counts)
            return {"cutoff": cutoff, **counts}


async def maintenance(k, every_s=3600):
    """Expire artifacts and trim analytics according to their respective retention policies."""
    await asyncio.sleep(60)
    while True:
        try:
            await k.artifact_cleanup.run("scheduled")
        except Exception:
            log.exception("Artifact cleanup failed")
        try:
            await k.log.cleanup(k.cfg.sched.bodies_days, k.cfg.sched.meta_days)
        except Exception:
            log.exception("Audit log cleanup failed")
        await asyncio.sleep(every_s)
