"""The `karspark` MCP server (Streamable HTTP at /mcp, same API keys as the HTTP API).

Generation tools submit jobs and wait up to `wait_s` (default 50 s): a finished image comes back as image
content plus its file URL; anything still running comes back as {job_id, state, eta_s} for get_job /
wait_job. Observability tools show what the box is doing right now, filtered by the caller's key
(owner keys see everything). Resources karspark://status, karspark://queue and karspark://jobs/{id} carry
the same data, with update notifications for clients that listen.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.utilities.types import Image
from mcp.server.subscriptions import InMemorySubscriptionBus, ResourceUpdated
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field

from .jobs import FINAL, JobError
from .keys import bearer
from .service import complete

INSTRUCTIONS = """karspark runs local media behind one API. Full playbook: docs/agents.md.
Kardata is the default mode. In content mode, Fish Drama 3 and ComfyUI share one GPU execution slot. Core owns
ordering, fair share, model-family batching and switching; agents do planning with their own model.
Text (model text or deepseek-v4.1-flash) selects DeepSeek V4.1 Flash and requires owner/coding permission, on every API.
Four requests share 1,048,576 context tokens. Reserve room for reasoning and output (up to 131,072 tokens).
Kardata loads Mistral 5 Nano with 16 slots. Use the explicit mistral-5-nano model with a coding-authorised key
once it is ready. Only the owner can leave Kardata mode.
An authorised text request starts one five-minute grace period while content continues, then core drains
Fish or checkpoints ComfyUI and loads text. Content queues until the text session and 30-minute idle hold
end. After 30 idle minutes, DeepSeek switches to content if media is queued and returns to Kardata otherwise.
Content returns to Kardata after 30 idle minutes.
Ordinary project keys cannot trigger text. Do not ask for mode changes to optimise media yourself.
Submit ready independent work early with submit_batch (1..100 items, within remaining tier quota), or the
single-job tools with wait_s=0. Core schedules individual submissions efficiently too. A batch is not a
workflow graph: collect dependencies first, then submit the next ready stage. Upload once, reuse file IDs.
Only the owner may submit voice_lora (indicf5-lora, indic-speak-lora, svara-tts-v1-lora) via submit_batch for an approved voice pilot.
Use an uploaded manifest file ID and 1..5000 ordered audio file IDs in clips. Keep training labels in
the private manifest. A voice_lora job never makes its adapter callable by other projects.
Pass idempotency_key on submits; batch retries must have the same payload. Never duplicate slow jobs.
Collect with wait_job, webhooks or events. Read waiting_for and eta_s; unknown estimates are null, not zero.
Tools: generate_image (flux2-dev default, flux3-klein faster); split_layers; generate_video (LTX-2.5);
compose_studio_video uses a recorded person and a studio background image, both uploaded file IDs.
Lighting and colour match the recorded person to the background by default. Use lighting_match="off" for the
original foreground colour. background_scale (1–2, default 1) zooms the background around its centre.
Pass grade neutral (default), warm or cool. Collect studio.mp4 with the source audio when present.
generate_talking_video (LTX-2.5 driven by an uploaded speech file: keyframe image + audio, optional
last_frame, or video to re-sync an existing clip; the face follows the audio incl. laughs; the MP4 carries
that audio; say who speaks in prompt/speaker, since LTX does not bind a track to one face); upscale_image/upscale_video; remove_background; estimate_depth; inpaint_image. Videos are silent unless
audio=sfx, which adds effects, never narration. Generate speech separately and mix externally.
generate_music makes a 10–30 second instrumental with ACE-Step. Set model="ace-music-v1-flash" in
content mode for a 10–60 second target with optional inline abc_score. Optional bpm and keyscale
guide the composition. Collect music.wav and receipt.json to keep the audio with its generation settings.
generate_speech defaults to IndexTTS-2.5 (built-in narrator-male or a reference). Explicit fish-drama-3
takes 1..700 text characters per chunk and either an uploaded voice with its exact voice_text (up to 4000
chars) to clone, or no voice: then optional voice_description (up to 500 chars, e.g. "young American
woman, mid-20s, warm, playful") designs a new voice. Described voices vary by seed and wording, so render
a 20-30 s clip once, keep it, and clone later lines from it. Inline tags like [whisper] [laughs] work in
text. In the four-slot Fish recipe, core may decode four ready same-project jobs that reuse one
reference file, transcript and sampling settings. The seed is per job, but batch peers can change the
take. Each job still has separate pause, cancel and output. Fish finishes a chunk or group before
yielding. Small helper jobs also use the shared GPU slot.
transcribe_audio accepts an uploaded audio file and explicit language en (English output), te
(Telugu/mixed English, native Telugu script) or hi (Hindi/mixed English, Devanagari script). It queues in content mode. Outputs are transcript.txt and
transcript.json with raw text, chunk provenance and quality flags. Completed inference is not verified
transcript accuracy. Inspect flags, names, numbers and missing phrases before downstream editing;
chunk windows are not word alignment. Do not translate or rewrite the raw transcript to guess words.
check_speaker_similarity scores voice-clone takes against a reference recording (ECAPA-TDNN, content mode):
one reference file_id plus 1..500 take file_ids (and optional labels). Per take: whole-take cosine score and
~3 s window scores; min_segment_score exposes a voice/accent drift inside one take. Scores are uncalibrated:
compare a take with its sibling seeds and with thresholds set from known-good takes of that reference.
Draft small and upscale only keepers. Fix seeds when editing prompts. Klein copies reference composition:
attach a character only if they belong in that shot; for clean anime avoid painterly/watercolor/texture,
use smooth flat cel colours, crisp line art, no grain, no paper texture.
status/queue/get_job/list_jobs/job_events/list_models/usage expose state with project ownership filtering.
Download job outputs within 48 hours of completion. Job history carries artifacts_expired_at after file cleanup.
User pauses require resume_job; system pauses resume automatically. Thermal holds mean wait for cooling.
Failed mode loads require owner recovery rather than endless resubmits. Coldcall/realtime routes, the
Qwen-27B planner and native-audio audit modes are retired. HTTP text streams send keepalives and time out
after 30 minutes waiting for a slot or 30 minutes without model output. For durable owner text use
generate_text(as_job=true). Core adds a max_tokens cap only when the caller supplies one."""


def build_mcp(k) -> MCPServer:
    bus = InMemorySubscriptionBus()
    mcp = MCPServer("karspark", title="karspark", instructions=INSTRUCTIONS, version="1.0", subscriptions=bus)
    mcp._karspark_bus = bus

    async def who(ctx: Context):
        p = await k.keys.verify(bearer(ctx.headers or {}))
        if not p:
            raise JobError("missing or invalid API key", 401)
        return p

    async def media(ctx, body, wait_s):
        p = await who(ctx)
        job, _ = await k.svc.submit(p, {k_: v for k_, v in body.items() if v is not None})
        view = await k.svc.wait(p, job["id"], min(float(wait_s or 0), 55))
        return await _result(k, p, view)

    # ---------------------------------------------------------------- generation
    @mcp.tool(description="Atomically submit 1..100 independent jobs across images, video, speech, music and utilities. "
                          "Core schedules all engines together. Respect your tier's remaining open-job quota. "
                          "Use file IDs as inputs, retain idempotency_key for retries, and collect with wait_job.")
    async def submit_batch(ctx: Context, jobs: list[dict], idempotency_key: str | None = None):
        p = await who(ctx)
        views, _ = await k.svc.submit_batch(p, jobs, idem_key=idempotency_key)
        return {"object": "list", "data": views}

    @mcp.tool(description="Owner-authorised DeepSeek V4.1 Flash (model 'text'). Requests in content wait through five-minute grace plus load. No "
                          "max_tokens needed (server default 131072). For long writing set as_job=true: it runs as a text job you can "
                          "wait_job, pause and resume, and the answer is in outputs[0].text. images (file_id/base64): "
                          "image inputs are forwarded to the configured text engine. json_schema: the "
                          "answer is JSON that matches this schema, enforced while decoding (shot lists, plans).")
    async def generate_text(ctx: Context, prompt: str, system: str | None = None, max_tokens: int | None = None,
                            reasoning_effort: str | None = None, temperature: float | None = None,
                            model: str = "text", images: list[str] | None = None, json_schema: dict | None = None,
                            priority: int | None = None, as_job: bool = False,
                            wait_s: float = 50, idempotency_key: str | None = None):
        if as_job:
            return await media(ctx, {"type": "text", "prompt": prompt, "system": system, "max_tokens": max_tokens,
                                     "reasoning_effort": reasoning_effort, "temperature": temperature,
                                     "model": model, "images": images, "json_schema": json_schema,
                                     "priority": priority, "idempotency_key": idempotency_key}, wait_s)
        p = await who(ctx)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / await k.files.resolve_input(p, x, Path(tmp), f"image_{i}", "image")
                     for i, x in enumerate(images or [])]
            return await complete(k, p, prompt=prompt, system=system, model=model, max_tokens=max_tokens,
                                  reasoning_effort=reasoning_effort, temperature=temperature, priority=priority,
                                  images=paths, json_schema=json_schema)

    @mcp.tool(description="Generate an image. model: flux2-dev (default; FLUX.2 [dev] + Turbo LoRA, 12 steps) or "
                          "flux3-klein (FLUX 3 Image Klein, 16 steps, faster). Up to 6 reference_images "
                          "(file_id/base64) for characters, outfits or style; loras for character LoRAs. size WxH.")
    async def generate_image(ctx: Context, prompt: str, size: str | None = None, reference_images: list[str] | None = None,
                             loras: list[dict] | None = None, steps: int | None = None, seed: int | None = None,
                             turbo: bool = True, model: str | None = None, priority: int | None = None,
                             idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "image", "model": model, "prompt": prompt, "size": size, "reference_images": reference_images,
                                 "loras": loras, "steps": steps, "seed": seed, "turbo": turbo, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Generate instrumental music with ACE-Step (10–30s) or ace-music-v1-flash (10–60s target, optional inline abc_score). "
                          "Optional bpm and keyscale (such as 'D minor') guide the music. "
                          "Returns music.wav and receipt.json with the generation settings.")
    async def generate_music(ctx: Context, prompt: str, duration: float = 25, seed: int = 0,
                             bpm: int | None = None, keyscale: str | None = None, model: str | None = None,
                             abc_score: str | None = None,
                             priority: int | None = None, idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "music", "prompt": prompt, "duration": duration, "seed": seed,
                                 "bpm": bpm, "keyscale": keyscale, "model": model, "priority": priority,
                                 "abc_score": abc_score,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Split an image into RGBA layers (background first) with Qwen-Image-Layered, for parallax. "
                          "prompt optionally describes the whole scene including hidden parts.")
    async def split_layers(ctx: Context, image: str, layers: int = 4, prompt: str | None = None,
                           resolution: int | None = None, seed: int | None = None, priority: int | None = None,
                           idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "layers", "image": image, "layers": layers, "prompt": prompt,
                                 "resolution": resolution, "seed": seed, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Cut the subject out of an image (BiRefNet matte). Returns two files: mask (white = "
                          "subject) and cutout (RGBA, background transparent). For 2.5D: the character layer.")
    async def remove_background(ctx: Context, image: str, priority: int | None = None,
                                idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "remove_background", "image": image, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Estimate depth (Depth Anything 3 mono-large). Returns depth (greyscale, near = white, "
                          "sky at the far end) and sky (white = sky), both at the input size. resolution: the longest "
                          "side the model sees, multiple of 14 (default 1008). For 2.5D: the parallax map.")
    async def estimate_depth(ctx: Context, image: str, resolution: int | None = None, priority: int | None = None,
                             idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "depth", "image": image, "resolution": resolution, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Fill part of an image (LaMa). Give mask (white = fill) or auto_mask='foreground' to "
                          "remove the subject in one job (the clean background behind characters for 2.5D). grow "
                          "widens the area in pixels (default 16). ~1 s; a flux3-klein edit is the slower, "
                          "better fill for big reveals.")
    async def inpaint_image(ctx: Context, image: str, mask: str | None = None, auto_mask: str | None = None,
                            grow: int | None = None, priority: int | None = None,
                            idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "inpaint", "image": image, "mask": mask, "auto_mask": auto_mask,
                                 "grow": grow, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Upscale an image. model: seedvr2-7b (default, best), seedvr2-7b-sharp, seedvr2-3b, "
                          "flux2-refine (anime-safe; optional prompt/loras), esrgan-anime (instant), esrgan-animevideo (faster, softer). scale 1-4.")
    async def upscale_image(ctx: Context, image: str, model: str = "seedvr2-7b", scale: float = 2,
                            prompt: str | None = None, loras: list[dict] | None = None, priority: int | None = None,
                            idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "upscale_image", "image": image, "model": model, "scale": scale,
                                 "prompt": prompt, "loras": loras, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Generate a video with LTX-2.5: text-to-video, image-to-video (first_frame), or "
                          "first-to-last (first_frame + last_frame). size multiple of 64, duration 1-20 s. "
                          "Silent by default; audio='sfx' adds sound effects only (never music or voices).")
    async def generate_video(ctx: Context, prompt: str, first_frame: str | None = None, last_frame: str | None = None,
                             duration: float = 5, size: str = "1280x720", fps: int = 24, audio: str = "none",
                             seed: int | None = None, priority: int | None = None,
                             idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "video", "prompt": prompt, "first_frame": first_frame, "last_frame": last_frame,
                                 "duration": duration, "size": size, "fps": fps, "audio": audio, "seed": seed,
                                 "priority": priority, "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Talking video with LTX-2.5: the mouth, jaw, face and small head moves follow an uploaded "
                          "audio file (speech, laughs, gasps). Give image (keyframe file_id) + audio, optionally "
                          "last_frame; or video (an existing clip) + audio to re-sync it: the shot is re-rendered between "
                          "the clip's first frame and its frame at the end of the audio. Length follows "
                          "the audio (from audio_start, or duration), at most 20 s. Say in prompt who speaks and how; "
                          "speaker names that person (e.g. 'the bearded man on the right'): one audio drives the "
                          "whole shot, it is not bound to one face. size multiple of 64, default 576x1024. The MP4 "
                          "carries the uploaded audio.")
    async def generate_talking_video(ctx: Context, prompt: str, audio: str, image: str | None = None,
                                     last_frame: str | None = None, video: str | None = None,
                                     speaker: str | None = None,
                                     size: str | None = None, fps: int | None = None,
                                     audio_start: float | None = None, duration: float | None = None,
                                     seed: int | None = None,
                                     priority: int | None = None, idempotency_key: str | None = None,
                                     wait_s: float = 50):
        return await media(ctx, {"type": "talking_video", "prompt": prompt, "audio": audio, "image": image,
                                 "last_frame": last_frame, "video": video, "speaker": speaker,
                                 "size": size, "fps": fps, "audio_start": audio_start, "duration": duration,
                                 "seed": seed, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Composite a recorded person over a studio image with Robust Video Matting. "
                          "Pass uploaded video and background file IDs. lighting_match adjusts the person's lighting "
                          "and colour to the background. background_scale zooms the background around its centre. "
                          "grade applies to the finished composite. Returns studio.mp4 with source audio when present.")
    async def compose_studio_video(ctx: Context, video: str, background: str,
                                   grade: Literal["neutral", "warm", "cool"] = "neutral",
                                   lighting_match: Literal["auto", "off"] = "auto",
                                   background_scale: Annotated[float, Field(strict=True, ge=1, le=2)] = 1.0,
                                   priority: int | None = None, idempotency_key: str | None = None,
                                   wait_s: float = 50):
        return await media(ctx, {"type": "studio_video", "video": video, "background": background,
                                 "grade": grade, "lighting_match": lighting_match, "background_scale": background_scale,
                                 "priority": priority, "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Upscale a video, keeping fps. model: seedvr2-3b (default), seedvr2-7b (hero shots), "
                          "esrgan-anime (anime: clean lines; scale 3 takes 720p to 4K; clips under ~8 s), "
                          "esrgan-animevideo (anime video model, ~10x faster, a little softer). scale 1-4.")
    async def upscale_video(ctx: Context, video: str, model: str = "seedvr2-3b", scale: float = 2,
                            priority: int | None = None,
                            idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "upscale_video", "video": video, "model": model, "scale": scale,
                                 "priority": priority, "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Narrate text with IndexTTS-2.5 (default) or fish-drama-3. "
                          "Fish clones an uploaded voice given its exact voice_text, or with no "
                          "voice designs one from voice_description (optional, <=500 chars). Fish text is 1..700 chars "
                          "and may carry tags like [whisper]. IndexTTS voice is 'narrator-male' (built in, the default) "
                          "or a file_id of a 3-15 s clean speech clip to clone. IndexTTS lang is EN (default), ZH, JA, "
                          "ES, FR, DE, KO, or YUE. Blank lines are paragraph breaks (pause_ms of silence). Up to "
                          "20000 characters; spell out numbers and abbreviations as you want them read.")
    async def generate_speech(ctx: Context, text: str, voice: str | None = None, lang: str | None = None,
                              pause_ms: int | None = None, seed: int | None = None, priority: int | None = None,
                              idempotency_key: str | None = None, wait_s: float = 50,
                              model: str | None = None, voice_text: str | None = None,
                              voice_description: str | None = None,
                              temperature: float | None = None, top_p: float | None = None,
                              top_k: int | None = None, epsilon_cutoff: float | None = None,
                              fp32_encoder: bool | None = None):
        lang = "EN" if lang is None else lang
        pause_ms = 600 if pause_ms is None else pause_ms
        return await media(ctx, {"type": "speech", "text": text, "voice": voice,
                                 "lang": lang, "pause_ms": pause_ms, "seed": seed, "priority": priority,
                                 "model": model, "voice_text": voice_text,
                                 "voice_description": voice_description, "temperature": temperature,
                                 "top_p": top_p, "top_k": top_k, "epsilon_cutoff": epsilon_cutoff, "fp32_encoder": fp32_encoder,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Transcribe recorded English, Telugu–English or Hindi–English mixed speech with "
                          "Indic-Transcribe Core. Required language: en for English in Latin script; te for "
                          "Telugu/mixed English in native Telugu script; hi for Hindi/mixed English in Devanagari. audio is an uploaded file_id. Returns transcript.txt/json, raw text and "
                          "quality flags; chunk windows are not word timestamps. Shares the content media queue.")
    async def transcribe_audio(ctx: Context, audio: str, language: str, priority: int | None = None,
                               idempotency_key: str | None = None, wait_s: float = 50):
        return await media(ctx, {"type": "transcription", "audio": audio, "language": language,
                                 "priority": priority, "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Speaker similarity (ECAPA-TDNN, VoxCeleb): does each take still sound like the reference "
                          "voice? reference is one uploaded audio file_id of the target speaker; takes is 1..500 audio "
                          "file_ids; labels (optional) names each take. Returns speaker_similarity.json with a whole-take "
                          "cosine score and window scores (window_s 3, hop_s 1.5 default) per take. Uncalibrated: compare "
                          "sibling takes. Shares the content media queue.")
    async def check_speaker_similarity(ctx: Context, reference: str, takes: list[str], labels: list[str] | None = None,
                                       window_s: float | None = None, hop_s: float | None = None,
                                       priority: int | None = None, idempotency_key: str | None = None,
                                       wait_s: float = 50):
        return await media(ctx, {"type": "speaker_similarity", "reference": reference, "takes": takes,
                                 "labels": labels, "window_s": window_s, "hop_s": hop_s, "priority": priority,
                                 "idempotency_key": idempotency_key}, wait_s)

    @mcp.tool(description="Upload a file (base64) for use as an input; returns its file_id.")
    async def upload_file(ctx: Context, name: str, data_base64: str) -> dict:
        import base64
        p = await who(ctx)
        f = await k.files.save(p, name, base64.b64decode(data_base64.split(",", 1)[-1]))
        return {"file_id": f["id"], "name": f["name"], "mime": f["mime"], "size": f["size"],
                "url": f"/v1/files/{f['id']}/content"}

    # ---------------------------------------------------------------- job control
    @mcp.tool(description="Get one of your jobs: state, progress (stage, step x/y), outputs, eta_s.")
    async def get_job(ctx: Context, job_id: str):
        p = await who(ctx)
        return await _result(k, p, await k.svc.get(p, job_id))

    @mcp.tool(description="Wait up to timeout_s (max 55) for a job to finish or pause; returns it.")
    async def wait_job(ctx: Context, job_id: str, timeout_s: float = 50):
        p = await who(ctx)
        return await _result(k, p, await k.svc.wait(p, job_id, min(float(timeout_s), 55)))

    @mcp.tool(description="Pause your job at its next safe point. Progress is kept; resume_job continues it.")
    async def pause_job(ctx: Context, job_id: str) -> dict:
        p = await who(ctx)
        return await k.svc.pause(p, job_id)

    @mcp.tool(description="Resume a paused job from its checkpoint.")
    async def resume_job(ctx: Context, job_id: str) -> dict:
        p = await who(ctx)
        return await k.svc.resume(p, job_id)

    @mcp.tool(description="Cancel a job (its partial work is discarded).")
    async def cancel_job(ctx: Context, job_id: str) -> dict:
        p = await who(ctx)
        return await k.svc.cancel(p, job_id)

    @mcp.tool(description="Change a job's priority (0 = most urgent .. 3 = batch), capped by your key's tier.")
    async def set_priority(ctx: Context, job_id: str, priority: int) -> dict:
        p = await who(ctx)
        return await k.svc.set_priority(p, job_id, priority)

    @mcp.tool(description="Ask for kardata, content or text mode. Only the owner can switch to or from Kardata. Owner requests skip the text grace but drain media safely. "
                          "Text needs coding permission. Project content requests wait out the text idle hold.")
    async def request_mode(ctx: Context, mode: str, hold_minutes: float | None = None) -> dict:
        p = await who(ctx)
        return await k.sched.request_mode(p, mode, hold_minutes)

    # ---------------------------------------------------------------- observability
    @mcp.tool(description="What the box is doing now: mode (+hold, pending requests, ETA), engines and loaded "
                          "models, memory/GPU, running jobs and text streams, queue depth by engine and priority.")
    async def status(ctx: Context) -> dict:
        p = await who(ctx)
        return await k.svc.status(p)

    @mcp.tool(description="List jobs (yours; owner keys can pass mine=false). state: queued,running,paused,... ")
    async def list_jobs(ctx: Context, state: str | None = None, type: str | None = None, mine: bool = True,
                        limit: int = 20) -> dict:
        p = await who(ctx)
        return {"jobs": await k.svc.list(p, state, type, mine, limit)}

    @mcp.tool(description="The order the scheduler will run waiting work in, and why (priority, aging, fair share).")
    async def queue(ctx: Context, engine: str | None = None) -> dict:
        p = await who(ctx)
        return {"queue": await k.svc.queue(p, engine)}

    @mcp.tool(description="A job's timeline: queued, started, paused by whom, preempted by which job, resumed...")
    async def job_events(ctx: Context, job_id: str) -> dict:
        p = await who(ctx)
        return {"events": await k.svc.events(p, job_id)}

    @mcp.tool(description="Every model: capability, which mode serves it, loaded now or not, defaults.")
    async def list_models(ctx: Context) -> dict:
        await who(ctx)
        return {"models": k.svc.models()}

    @mcp.tool(description="Your usage (requests, tokens, jobs) since a unix time (default 30 days); owner: per project.")
    async def usage(ctx: Context, since: float | None = None) -> dict:
        p = await who(ctx)
        return await k.svc.usage(p, since)

    @mcp.tool(description="Owner only: the latest request log entries (id, project, model, status, timings).")
    async def recent_requests(ctx: Context, limit: int = 20, project: str | None = None, model: str | None = None) -> dict:
        p = await who(ctx)
        if not p.is_admin:
            raise JobError("owner only", 403)
        rows = await k.log.requests(model=model, limit=limit)
        if project:
            rows = [r for r in rows if r["project"] == project]
        return {"requests": rows}

    # ---------------------------------------------------------------- resources
    # Static resources get no caller context, so they show the view every key may see (other projects'
    # jobs anonymised); the status/queue tools give the caller's own detail.
    @mcp.resource("karspark://status", mime_type="application/json", description="Live status, anonymised.")
    async def status_res() -> str:
        return json.dumps(await k.svc.status(None), default=str)

    @mcp.resource("karspark://queue", mime_type="application/json", description="The dispatch order, anonymised.")
    async def queue_res() -> str:
        return json.dumps(await k.svc.queue(None), default=str)

    @mcp.resource("karspark://jobs/{job_id}", mime_type="application/json", description="One job, live.")
    async def job_res(job_id: str, ctx: Context) -> str:
        p = await who(ctx)
        return json.dumps(await k.svc.get(p, job_id), default=str)

    return mcp


PREVIEW_PX = 768
INLINE_BUDGET = 600 * 1024   # one MCP reply is one SSE event; clients cap it at 1 MB and base64 adds a third


def _preview(raw: bytes, mime: str):
    """A small inline copy of an output image (full size stays at its URL): JPEG, or PNG when it has alpha."""
    try:
        from PIL import Image as PImage
        im = PImage.open(io.BytesIO(raw))
        im.thumbnail((PREVIEW_PX, PREVIEW_PX))
        buf = io.BytesIO()
        if im.mode in ("RGBA", "LA", "P"):
            im.save(buf, "PNG", optimize=True)
            return buf.getvalue(), "png"
        im.convert("RGB").save(buf, "JPEG", quality=85)
        return buf.getvalue(), "jpeg"
    except Exception:             # not decodable: inline as is when small enough
        return raw, mime.split("/")[-1]


async def _result(k, p, view):
    """A finished image job -> small preview images + the job (full size at outputs[].url); otherwise the job."""
    if view.get("artifacts_expired_at") is not None:
        return view
    if view["state"] == "succeeded" and view["kind"] == "transcription":
        for output in view.get("outputs") or []:
            if output.get("name") == "transcript.json":
                f = await k.files.get(p, output["file_id"])
                if f["size"] <= INLINE_BUDGET:
                    transcript = json.loads(k.files.path(f).read_text())
                    summary = {key: transcript[key] for key in
                               ("text", "language", "model_revision", "duration_s", "quality", "timing")}
                    combined = {**view, "transcription": summary}
                    if len(json.dumps(combined, ensure_ascii=True).encode()) <= INLINE_BUDGET:
                        return combined
                return {**view, "note": "Full transcript is in outputs[].url; it exceeds the inline reply budget."}
    if view["state"] == "succeeded" and view["kind"] == "speaker_similarity":
        for output in view.get("outputs") or []:
            if output.get("name") == "speaker_similarity.json":
                f = await k.files.get(p, output["file_id"])
                result = json.loads(k.files.path(f).read_text())
                compact = {"summary": result["summary"], "scoring": result["scoring"],
                           "takes": [{key: t[key] for key in ("index", "label", "score", "min_segment_score",
                                                             "min_segment_start_s")} for t in result["takes"]]}
                combined = {**view, "speaker_similarity": compact}
                if len(json.dumps(combined, ensure_ascii=True).encode()) <= INLINE_BUDGET:
                    return combined
                return {**view, "speaker_similarity": {"summary": result["summary"]},
                        "note": "Per-take scores are in outputs[].url; they exceed the inline reply budget."}
    if view["state"] == "succeeded" and view["kind"] in ("image", "layers", "upscale_image"):
        blocks = []
        total = 0
        for o in view["outputs"] or []:
            f = await k.files.get(p, o["file_id"])
            data, fmt = _preview(k.files.path(f).read_bytes(), o["mime"])
            if total + len(data) > INLINE_BUDGET:  # big batches: URLs only
                break
            total += len(data)
            blocks.append(Image(data=data, format=fmt))
        view = {**view, "note": f"inline images are previews (<= {PREVIEW_PX} px); full size at outputs[].url"}
        return [*blocks, json.dumps(view, default=str)]
    if view["state"] not in FINAL and view["state"] != "paused":
        view = {**view, "note": "still running; call wait_job(job_id) or get_job(job_id)"}
    return view


async def _relay(k, mcp):
    """Our event bus -> MCP resource-updated notifications."""
    bus = mcp._karspark_bus
    last_status = 0.0
    with k.bus.subscribe() as q:
        while True:
            topic, ev = await q.get()
            with contextlib.suppress(Exception):
                if topic == "job" and ev.get("job_id"):
                    await bus.publish(ResourceUpdated(uri=f"karspark://jobs/{ev['job_id']}"))
                    await bus.publish(ResourceUpdated(uri="karspark://queue"))
                if time.monotonic() - last_status > 1:  # coalesce bursts
                    last_status = time.monotonic()
                    await bus.publish(ResourceUpdated(uri="karspark://status"))


class _Auth:
    """Rejects /mcp requests without a valid key before the MCP session machinery sees them, and tags the
    request log row with the caller."""

    def __init__(self, app, k):
        self.app, self.k = app, k

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {kk.decode().lower(): v.decode() for kk, v in scope.get("headers", [])}
            p = await self.k.keys.verify(bearer(headers))
            if not p:
                body = b'{"error": {"message": "missing or invalid API key", "type": "authentication_error"}}'
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": body})
                return
            scope.setdefault("state", {}).setdefault("log", {}).update(key_id=p.key_id, project=p.name, tier=p.tier.name)
        await self.app(scope, receive, send)


def mount(app, k, mcp):
    """POST/GET/DELETE /mcp (exact path, no redirect). Returns the coroutine that relays notifications."""
    from starlette.routing import Route

    # Host checks are for browsers on localhost (DNS rebinding); every call here needs a key anyway.
    sub = mcp.streamable_http_app(streamable_http_path="/mcp", transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False))
    app.router.routes.append(Route("/mcp", endpoint=_Auth(sub, k)))
    return lambda: _relay(k, mcp)
