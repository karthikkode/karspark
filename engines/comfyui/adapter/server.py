#!/usr/bin/env python3
"""karspark ComfyUI adapter: one process in front of ComfyUI, inside the karspark/comfyui container.

karspark-core is the only caller. It owns jobs, queues and files; this adapter turns one job into one
ComfyUI run and reports on it. Jobs share a directory with core, mounted at /jobs:

  /jobs/<job_id>/in/...        inputs, written by core (ComfyUI's input folder is /jobs)
  /jobs/<job_id>/out/...       outputs (ComfyUI's output folder is /jobs too)
  /jobs/<job_id>/ckpt/...      sampler checkpoints (karspark_nodes), so a paused job keeps its progress
  /jobs/<job_id>/progress.json current stage and step
  /jobs/<job_id>/PAUSE         pause request, checked at every sampling step

API (127.0.0.1 only; the recipe publishes it to core, never to the network):
  POST /v1/run              {job_id, run_id, kind, params, inputs} -> 202 {prompt_id}  (400 on a bad graph)
  GET  /v1/jobs/{id}        {state: running|succeeded|paused|cancelled|failed, progress, outputs, error}
  POST /v1/jobs/{id}/pause  stop at the next sampling step, keeping a checkpoint
  POST /v1/jobs/{id}/cancel stop now; checkpoints are left for core to delete
  POST /v1/free             unload ComfyUI's cached models and stop the speech worker (between model families,
                            or before a mode switch)
  GET  /v1/models, /health
  everything else is proxied to ComfyUI unchanged (UI, native API, websockets) for /comfyui/ on core.

Resume = POST /v1/run again with the same job_id and a new run_id: finished stages are read back and the
interrupted stage continues from its saved step.

Speech jobs (kind "speech", IndexTTS-2.5) don't go through ComfyUI: the adapter hands them to a worker
process in its own venv (../tts/worker.py), started on first use and stopped by /v1/free. Same job folder,
same PAUSE file, same states. Transcription (../asr/worker.py) and speaker similarity (../speaker/worker.py)
work the same way. The speaker worker is started per job and exits before the job's state is final.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

sys.path.insert(0, os.path.dirname(__file__))
import workflows  # noqa: E402

COMFY = "http://127.0.0.1:8188"
COMFY_ARGS = os.environ.get("COMFY_ARGS", "").split()
JOBS = Path(os.environ.get("JOBS_DIR", "/jobs"))
VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv")
TTS_CMD = ["/opt/tts/venv/bin/python", "/opt/tts/worker.py"]
TTS_ENV = {**os.environ, "PYTHONPATH": "/opt/indextts", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
ASR_CMD = ["/opt/asr/venv/bin/python", "/opt/asr/worker.py"]
ASR_ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
SPK_CMD = ["/opt/spk/venv/bin/python", "/opt/spk/worker.py"]


def start_comfy():
    cmd = [sys.executable, "/opt/comfyui/main.py", "--listen", "127.0.0.1", "--port", "8188",
           "--disable-auto-launch", "--output-directory", str(JOBS), "--input-directory", str(JOBS), *COMFY_ARGS]
    print("[adapter] starting:", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd)


async def wait_comfy(session, proc):
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"[adapter] ComfyUI exited with {proc.returncode}")
        try:
            async with session.get(f"{COMFY}/system_stats", timeout=aiohttp.ClientTimeout(total=3)) as r:
                if r.status == 200:
                    print("[adapter] ComfyUI is up", flush=True)
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(1)


def err(msg, status=400, **extra):
    return web.json_response({"error": {"message": msg, **extra}}, status=status)


def job_dir(job_id):
    if not job_id or "/" in job_id or job_id.startswith("."):
        raise web.HTTPBadRequest(text="bad job_id")
    return JOBS / job_id


# ---------------------------------------------------------------- speech worker
class Speech:
    """One on-demand worker process; one request at a time over stdin/stdout JSON lines."""

    def __init__(self, cmd=TTS_CMD, env=TTS_ENV, cwd="/opt/indextts", name="IndexTTS", action="synth"):
        self.proc = None
        self.lock = asyncio.Lock()
        self.cmd, self.env, self.cwd, self.name, self.action = cmd, env, cwd, name, action

    async def synth(self, spec):
        async with self.lock:
            if self.proc is None or self.proc.returncode is not None:
                print(f"[adapter] starting the {self.name} worker", flush=True)
                self.proc = await asyncio.create_subprocess_exec(
                    *self.cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=self.env,
                    cwd=self.cwd, limit=1 << 20)
            self.proc.stdin.write((json.dumps({"cmd": self.action, **spec}) + "\n").encode())
            await self.proc.stdin.drain()
            line = await self.proc.stdout.readline()
            if not line:
                code = await self.proc.wait()
                self.proc = None
                return {"state": "failed", "error": {"message": f"{self.name} worker exited ({code}); see the engine log"}}
            out = json.loads(line)
            if out.get("state") == "failed" and isinstance(out.get("error"), str):
                out["error"] = {"message": out["error"]}
            return out

    async def stop(self):
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 30)
            except asyncio.TimeoutError:
                self.proc.kill()
                await asyncio.wait_for(self.proc.wait(), 10)
        self.proc = None


SPEECH = Speech()
TRANSCRIPTION = Speech(ASR_CMD, ASR_ENV, "/opt/asr", "Indic-Transcribe", "transcribe")
# One process per job: it exits before the job's terminal state is published, so no speaker model stays
# resident next to Fish or a ComfyUI family (its family is None in core: no /v1/free between jobs).
SPEAKER = Speech(SPK_CMD, ASR_ENV, "/opt/spk", "ECAPA speaker", "score")
STUDIO = Speech([sys.executable, "/opt/studio/worker.py"], ASR_ENV, "/opt/studio", "studio video", "render")
MUSIC = Speech(["/opt/music/venv/bin/python", "/opt/music/worker.py"], ASR_ENV, "/opt/music", "ACE-Step", "generate")
FLASH = Speech(["/ace/venv/bin/python", "/ace/worker.py"], ASR_ENV, "/ace", "ACE Music Flash", "generate")
VOICE_LORA = Speech(["/opt/indicf5/venv/bin/python", "/opt/indicf5/worker.py"], ASR_ENV,
                    "/opt/indicf5", "IndicF5 LoRA", "voice_lora")
WORKERS = {"music": MUSIC, "speech": SPEECH, "transcription": TRANSCRIPTION, "speaker_similarity": SPEAKER,
           "studio_video": STUDIO, "voice_lora": VOICE_LORA}
ONESHOT = (SPEAKER, STUDIO, MUSIC, FLASH, VOICE_LORA)


async def _run_speech(job_id, spec, worker=SPEECH):
    cur = RUNS[job_id]
    try:
        out = await worker.synth(spec)
    except Exception as e:       # never leave the job "running" forever
        # A protocol/connection error does not prove the child has stopped using the GPU.
        # Wait for its exit before publishing a terminal state to core.
        try:
            await worker.stop()
        except Exception as stop_error:
            out = {"state": "lost", "error": {"message": f"{worker.name}: cannot confirm worker stop: {stop_error}"}}
        else:
            out = {"state": "failed", "error": {"message": f"{worker.name}: {type(e).__name__}: {e}"}}
    if worker in ONESHOT and out.get("state") != "lost":
        try:
            await worker.stop()
        except Exception as stop_error:
            out = {"state": "lost", "error": {"message": f"{worker.name}: cannot confirm worker stop: {stop_error}"}}
    if out.get("state") == "paused" and cur["cancel"]:
        out = {"state": "cancelled"}
    elif out.get("state") == "succeeded" and cur["cancel"]:
        out = {"state": "cancelled"}
    (JOBS / job_id / "PAUSE").unlink(missing_ok=True)
    cur["final"] = out


# ---------------------------------------------------------------- talking video: probe and fit the audio
def prepare_talk(d, params, inputs, ctx):
    """talking_video: measure the audio (and the clip, when re-syncing), pick the frame count, and write the
    audio cut from audio_start and padded with silence to exactly the clip's length as in/talk_audio.wav
    (16-bit PCM). Sets ctx["talk"] (and ctx["talk_size"] for a re-sync); returns the inputs pointing at it."""
    import wave

    import av
    import numpy as np

    def decode_audio(path):
        try:
            with av.open(str(path)) as c:
                stream = next(s for s in c.streams if s.type == "audio")
                rate, chunks = stream.rate, []
                for frame in c.decode(stream):
                    a = frame.to_ndarray()
                    if a.dtype.kind == "i":
                        a = a.astype(np.float32) / np.iinfo(a.dtype).max
                    if not frame.format.is_planar:       # packed: (1, samples*channels)
                        a = a.reshape(-1, len(frame.layout.channels)).T
                    chunks.append(a.astype(np.float32))
        except (StopIteration, av.error.FFmpegError, OSError) as e:
            raise workflows.WorkflowError(f"audio can't be read: {e}")
        if not chunks:
            raise workflows.WorkflowError("audio is empty")
        return np.concatenate(chunks, axis=1), rate

    samples, rate = decode_audio(JOBS / inputs["audio"])
    media = {"audio_s": samples.shape[1] / rate}
    resync = bool(inputs.get("video"))
    if resync:
        try:
            with av.open(str(JOBS / inputs["video"])) as c:
                vs = c.streams.video[0]
                fps = float(vs.average_rate or vs.guessed_rate or 24)
                n = sum(1 for _ in c.decode(vs))
                ctx["talk_size"] = (vs.width // 64 * 64, vs.height // 64 * 64)
        except (IndexError, av.error.FFmpegError, OSError) as e:
            raise workflows.WorkflowError(f"video can't be read: {e}")
        if min(ctx["talk_size"]) < 256:
            raise workflows.WorkflowError("the video must be at least 256 px on each side")
        media.update(video_frames=n, video_fps=fps)
    plan = workflows.talking_plan({**params, "_resync": resync}, media)
    start = int(round(plan["audio_start"] * rate))
    want = int(round(plan["seconds"] * rate))
    cut = samples[:, start:start + want]
    if cut.shape[1] < want:
        cut = np.pad(cut, ((0, 0), (0, want - cut.shape[1])))
    pcm = (np.clip(cut, -1, 1) * 32767).astype("<i2").T.copy()
    out = d / "in" / "talk_audio.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    ctx["talk"] = {**plan, "audio_start": 0.0, "audio_s": media["audio_s"]}
    return {**inputs, "audio": f"{d.name}/in/talk_audio.wav"}


# ---------------------------------------------------------------- jobs
# job_id -> {"prompt_id", "run_id", "cancel": bool, "final": dict | None}. Lost on restart, which also
# restarts ComfyUI; core then sees 404 and runs the job again from its checkpoints.
RUNS = {}


async def run(request):
    body = await request.json()
    job_id, kind = body.get("job_id"), body.get("kind")
    d = job_dir(job_id)
    cur = RUNS.get(job_id)
    if cur and cur["final"] is None:
        return err("job is already running", 409)
    (d / "out").mkdir(parents=True, exist_ok=True)
    (d / "PAUSE").unlink(missing_ok=True)
    (d / "progress.json").unlink(missing_ok=True)
    run_id = body.get("run_id") or str(time.time_ns())
    ctx = {"job_dir": str(d), "run_id": run_id, "out": f"{job_id}/out"}
    params = body.get("params") or {}
    inputs = {k: (f"{job_id}/in/{v}" if isinstance(v, str) else [f"{job_id}/in/{x}" for x in v])
              for k, v in (body.get("inputs") or {}).items()}
    try:
        if kind == "talking_video":
            inputs = await asyncio.to_thread(prepare_talk, d, params, inputs, ctx)
        graph = workflows.build(kind, params, inputs, ctx)
    except workflows.WorkflowError as e:
        return err(str(e))
    worker = FLASH if kind == "music" and graph["model"] == "ace-music-v1-flash" else WORKERS.get(kind)
    if worker is not None:
        RUNS[job_id] = {"prompt_id": None, "run_id": run_id, "cancel": False, "final": None, "speech": True}
        asyncio.ensure_future(_run_speech(job_id, graph, worker))
        return web.json_response({"prompt_id": None, "run_id": run_id}, status=202)
    session = request.app["session"]
    async with session.post(f"{COMFY}/prompt", json={"prompt": graph, "client_id": "karspark"}) as r:
        res = await r.json()
    if r.status != 200:
        return err("ComfyUI rejected the workflow", 400, detail=res)
    RUNS[job_id] = {"prompt_id": res["prompt_id"], "run_id": run_id, "cancel": False, "final": None}
    return web.json_response({"prompt_id": res["prompt_id"], "run_id": run_id}, status=202)


def _progress(d):
    try:
        return json.loads((d / "progress.json").read_text())
    except (OSError, ValueError):
        return None


async def _final_state(session, job_id, entry):
    """ComfyUI's verdict on a finished prompt, mapped onto karspark states."""
    status = entry.get("status", {})
    if status.get("completed") and RUNS[job_id]["cancel"]:
        return {"state": "cancelled"}   # finished before the cancel took effect; the caller asked to drop it
    if status.get("completed"):
        outputs = []
        for node_out in entry.get("outputs", {}).values():
            for key in ("images", "gifs", "videos", "audio"):
                for f in node_out.get(key) or []:
                    if isinstance(f, dict) and f.get("type", "output") == "output":
                        outputs.append("/".join(p for p in (f.get("subfolder"), f["filename"]) if p))
        return {"state": "succeeded", "outputs": outputs}
    msgs = [m[0] for m in status.get("messages", []) if m]
    if "execution_interrupted" in msgs:
        if RUNS[job_id]["cancel"]:
            return {"state": "cancelled"}
        return {"state": "paused"}
    detail = next((m[1] for m in status.get("messages", []) if m and m[0] == "execution_error"), None)
    if not isinstance(detail, dict):
        return {"state": "failed", "error": {"message": "ComfyUI job failed", "status": status}}
    # callers get the cause in one line; the full traceback stays in the ComfyUI container log
    return {"state": "failed", "error": {
        "message": f"{detail.get('node_type')} (node {detail.get('node_id')}): {detail.get('exception_type')}: "
                   f"{str(detail.get('exception_message', '')).strip()}",
        "node_type": detail.get("node_type"), "exception_type": detail.get("exception_type"),
        "traceback_tail": "".join(detail.get("traceback") or [])[-1500:]}}


async def job_status(request):
    job_id = request.match_info["id"]
    d = job_dir(job_id)
    cur = RUNS.get(job_id)
    if not cur:
        return err("unknown job", 404)
    if cur["final"] is None and not cur.get("speech"):
        session = request.app["session"]
        async with session.get(f"{COMFY}/history/{cur['prompt_id']}") as r:
            h = await r.json()
        if cur["prompt_id"] in h:
            cur["final"] = await _final_state(session, job_id, h[cur["prompt_id"]])
            (d / "PAUSE").unlink(missing_ok=True)
            async with session.post(f"{COMFY}/history", json={"delete": [cur["prompt_id"]]}):
                pass
        elif cur["cancel"] and not await _queued_or_running(session, cur["prompt_id"]):
            # deleted from ComfyUI's queue before it ran: it will never reach the history
            cur["final"] = {"state": "cancelled"}
            (d / "PAUSE").unlink(missing_ok=True)
    out = cur["final"] or {"state": "running"}
    return web.json_response({**out, "job_id": job_id, "run_id": cur["run_id"], "progress": _progress(d)})


async def _queued_or_running(session, prompt_id):
    async with session.get(f"{COMFY}/queue") as r:
        q = await r.json()
    return any(item[1] == prompt_id for key in ("queue_running", "queue_pending") for item in q.get(key, []))


async def pause(request):
    job_id = request.match_info["id"]
    cur = RUNS.get(job_id)
    if not cur or cur["final"] is not None:
        return err("job is not running", 409)
    (job_dir(job_id) / "PAUSE").touch()
    return web.json_response({"state": "pausing"}, status=202)


async def cancel(request):
    job_id = request.match_info["id"]
    cur = RUNS.get(job_id)
    if not cur or cur["final"] is not None:
        return err("job is not running", 409)
    cur["cancel"] = True
    # The PAUSE flag stops the sampler at its next step even if the prompt starts after the interrupt below
    # (ComfyUI skips an interrupt for a prompt that is dequeued but not executing yet).
    (job_dir(job_id) / "PAUSE").touch()
    if cur.get("speech"):
        return web.json_response({"state": "cancelling"}, status=202)   # the worker stops at the next chunk
    session = request.app["session"]
    async with session.post(f"{COMFY}/queue", json={"delete": [cur["prompt_id"]]}):
        pass
    async with session.post(f"{COMFY}/interrupt", json={"prompt_id": cur["prompt_id"]}):
        pass
    return web.json_response({"state": "cancelling"}, status=202)


async def free(request):
    if any(r["final"] is None for r in RUNS.values()):
        return err("cannot free models while a job is running", 409)
    await SPEECH.stop()              # process exit frees all worker memory before acknowledging
    await TRANSCRIPTION.stop()
    for worker in ONESHOT:
        await worker.stop()
    async with request.app["session"].post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True}) as r:
        return web.json_response({"ok": r.status == 200})


async def models(request):
    return web.json_response({"object": "list", "data": [
        {"id": m, "object": "model", "owned_by": "karspark", "kind": kind, "default": i == 0}
        for kind, names in workflows.MODELS.items() for i, m in enumerate(names)]})


async def health(request):
    return web.Response(text="ok")


# ---------------------------------------------------------------- transparent proxy (UI, native API, websockets)
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}


async def proxy(request):
    session = request.app["session"]
    url = f"{COMFY}{request.rel_url}"
    if request.headers.get("upgrade", "").lower() == "websocket":
        ws_client = web.WebSocketResponse()
        await ws_client.prepare(request)
        async with session.ws_connect(url.replace("http://", "ws://")) as ws_up:
            async def up_to_client():
                async for msg in ws_up:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        await ws_client.send_str(msg.data)
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        await ws_client.send_bytes(msg.data)
            task = asyncio.ensure_future(up_to_client())
            async for msg in ws_client:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await ws_up.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await ws_up.send_bytes(msg.data)
            task.cancel()
        return ws_client
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP and k.lower() != "authorization"}
    body = await request.read()
    async with session.request(request.method, url, headers=headers, data=body or None, allow_redirects=False) as r:
        resp = web.StreamResponse(status=r.status, headers={k: v for k, v in r.headers.items() if k.lower() not in HOP})
        await resp.prepare(request)
        async for chunk in r.content.iter_chunked(1 << 16):
            await resp.write(chunk)
        await resp.write_eof()
        return resp


async def on_startup(app):
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
    await wait_comfy(app["session"], app["proc"])


async def on_cleanup(app):
    await SPEECH.stop()
    await TRANSCRIPTION.stop()
    for worker in ONESHOT:
        await worker.stop()
    await app["session"].close()
    app["proc"].terminate()


def main():
    JOBS.mkdir(parents=True, exist_ok=True)
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app["proc"] = start_comfy()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/run", run)
    app.router.add_get("/v1/jobs/{id}", job_status)
    app.router.add_post("/v1/jobs/{id}/pause", pause)
    app.router.add_post("/v1/jobs/{id}/cancel", cancel)
    app.router.add_post("/v1/free", free)
    app.router.add_route("*", "/{tail:.*}", proxy)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), print=None)


if __name__ == "__main__":
    main()
