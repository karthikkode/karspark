# Using karspark from an agent

Native audio experiment (2026-11-03): gemma4-12b-listener accepts native input_audio
parts at /v1/chat/completions with a project key, in listening mode. No text-only
calls; external drivers do ordinary text work. Maximum combined input 29.5 seconds.
Treat edit suggestions/timestamps as unverified until evaluated against the recording.

For LLM agents (Claude Code, opencode, the creative-mode planner, scripts written by agents) in **other
projects** that call karspark. It covers how to get results quickly without wasting the box. The contract
itself is [integrating.md](integrating.md); exact routes are in [api.md](api.md); MCP setup is in
[mcp.md](mcp.md). Agents changing **this repo** start at [CLAUDE.md](../CLAUDE.md) and [README.md](README.md).

The MCP server sends a short version of this page as its `instructions` on connect
(`core/karspark/mcp_server.py`). Keep the two in sync.

## The rules

1. **Use `model="text"`.** It is whatever LLM is loaded and never waits. Naming `qwen3.8-27b` while the box
   is in coding mode waits for a mode switch, which can take the whole coding hold (30 min) plus the load.
2. **Upload once, reuse the `file_id`.** Never re-send a character sheet as base64 on every job.
3. **Submit everything independent first, then wait.** ComfyUI runs one media job at a time. With a queue,
   the scheduler can run jobs for the already-loaded model first (up to 3 skips per job) and avoid 30–60 s
   weight swaps. Submit with `wait_s=0` (MCP) or no `wait` (HTTP), then `wait_job` each one.
4. **Plan by model family:** all FLUX images, then all layer splits, then all LTX videos, then all SeedVR2
   upscales. Interleaving them (image, video, image, video) forces a swap each time. The small models
   (`esrgan-*`, `remove_background`, `estimate_depth`, `inpaint_image`) never swap: mix them freely with images.
   Narration (`generate_speech`) is a family of its own: do all of it in one batch.
5. **Draft cheap, finish expensive.** Iterate on small images (`832x1216` or less), the default 12 steps,
   and 2–3 s clips at 768x512. Upscale or refine only what the user keeps. Fix the `seed` when only the
   prompt changes, so differences come from the prompt.
6. **Always send an idempotency key** (`Idempotency-Key` header, `idempotency_key` on MCP generation tools;
   the Python SDK does it for you). A retried call then returns the same job instead of a duplicate. After a
   dropped call without one, `list_jobs` before resubmitting.
7. **Wait with long-polls, never tight loops.** `wait_job` / `GET /v1/jobs/{id}/wait?timeout=50` returns as
   soon as the job ends. Webhooks are better still for services. Never poll faster than every 5 s.
8. **Read `eta_s` and tell the user.** If it is large (a mode switch or a long queue), say so and do other
   work. Don't cancel and resubmit; that only moves you to the back of the queue.
9. **Use the lowest priority that is good enough.** P3 (batch) for bulk and overnight work: it runs whenever
   the GPU is free and steps aside for urgent work without losing progress. Your tier caps priority anyway.
10. **Pause instead of cancel** when the work might still be wanted. A paused job keeps every finished step
    and resumes exactly.
11. **Don't set `max_tokens`.** karspark sets no cap, so the model finishes its answer however long it is.
    Only a model stuck repeating itself is stopped, with an error that says so. The planner thinks before it
    answers, and on long prose that can take many minutes: submit long writing as a text job
    (`generate_text(as_job=true)` on MCP; it survives pauses and mode switches), or pass `reasoning_effort="none"` when you want only the text.
    `progress.reasoning_chars` shows the thinking as it grows.
12. **Ask for JSON, plan in parallel.** `generate_text(json_schema=...)` returns JSON that matches the schema
    (enforced while decoding, so no repair loop). The creative planner serves 4 requests at once: write the
    outline first, then the scenes as parallel calls, and start generating images for the first scenes while
    the rest are still being written. `images=[...]` lets the planner look at a keyframe and check it against
    the brief (wrong era, wrong character), so you regenerate only the misses. Ask about concrete, visible things
   with a schema ("ground surface: dirt / cobblestone / asphalt / ...", "painted road markings?"): asked
   "anything modern?", the planner passed two keyframes with asphalt roads; asked about the road surface, it
   caught both and passed the clean one. 2–4 s a check, on the planner, so it runs beside ComfyUI. Don't ask
   "which of these forbidden things appear?" as a list: it echoes the whole list back, even for a cottage
   interior. One boolean or enum per thing. Keep each schema'd answer small: a world bible with a 42-scene
   outline inside it came back with every beat empty; the same outline asked on its own was fine. A text job
   stopped for repeating itself (about 1 in 45 scene plans) is safe to resubmit under a new idempotency key.
13. **Videos are silent; voices come from TTS.** `audio="sfx"` adds sound effects only; the video model never
    makes music or voices. For narration or dialogue use `generate_speech` (IndexTTS-2.5, built-in
    `narrator-male` or a cloned clip) and mux it onto the video. Music is never generated.

## Before a big batch: look first

`status()` (MCP) or `GET /v1/status` tells you:

| field | what to do with it |
|---|---|
| `mode.current` = `coding`, with a `hold` | media waits until the hold ends (up to 30 min after the owner's last coding request). Submit anyway, report `eta_s`, don't spin |
| `mode.switching` | a switch is loading models; text and jobs wait for it |
| `mode.current` = `coldcall` | a voice client holds the box. Text and media wait until someone moves it out (it never leaves by itself). Tell the user; don't spin |
| queue depth by engine and priority | a long P1/P2 queue ahead of your P3 batch means hours, not minutes |
| `engines[].loaded` for ComfyUI | which model family is warm: start with jobs for that family |
| an engine in `failed` | report it to the user; retrying won't help |

`queue()` shows the exact dispatch order and why (priority, aging, fair share), so you can see where your
jobs stand.

## What happens to your request in each mode

| box is in | you send | result |
|---|---|---|
| `coding` | text, `model="text"` | served by Flash-Next at once (any key). It does not extend the coding hold |
| `coding` | a media job | queued. It runs after the hold, when the box switches to `creative` by itself; `eta_s` includes the switch |
| `coding` | `request_mode("creative")` | owner: switches now. Other keys: `202 pending`, applied by itself after the hold |
| `creative` | text, `model="text"` | the planner LLM (4 concurrent streams) |
| `creative` | text, `model="qwen3.8-flash"` | owner keys only: the box switches to coding (~4.5 min load) and running media jobs pause. Avoid unless the owner asked |
| `creative` | a media job | queued for ComfyUI, one at a time, in priority / fair-share order |
| `coldcall` | text (even `model="text"`) or a media job | waits. `coldcall` has no text model or ComfyUI and is **sticky**: no idle return, no demand or coding pull |
| `coldcall` | `request_mode(...)` | owner or coldcall key: switches now. Other keys: `202 pending` until no realtime session, job or stream is live |
| any | `POST /v1/mode {"mode": "coldcall"}` | coldcall or owner key: switches now (~30 s). Then use the realtime voice routes below |

## Realtime voice (coldcall mode)

Only for a project with a `coldcall`-tier key (a live call client). Use HTTP and WebSocket, not MCP; there is
no MCP tool. Full contract: [api.md](api.md#realtime-voice-coldcall-mode).

- `POST /v1/tts/stream {"text", "voice": "us-female" | "us-male" | "uk-female" | "uk-male"}` returns a
  **sequence of complete WAV files**, one per sentence (24 kHz mono). Split the body on `RIFF` headers and play
  each in order. First audio arrives in ~0.1–0.15 s.
- `WS /v1/asr/stream`: put the key in the `Authorization: Bearer` header. Send binary 16 kHz mono int16 PCM and
  read `{"type": "partial", "text"}` (about every 0.3 s of audio). Send `{"type": "end"}` to get
  `{"type": "final", "text"}`. Close codes: `4401` bad key, `4429` rate limited, `4503` voice not loaded
  (request `coldcall` first), `4502` the engine failed (retry).
- When the calls are done, move the box back (`POST /v1/mode {"mode": "coding"}` with an owner key, or
  `creative`). Until then every other project waits.

## What things cost

Measured on the box where a number is given; the rest is measured in phase 0 and filled in here.

| operation | engine | time |
|---|---|---|
| text, Flash-Next | coding mode | 70 tok/s one stream, ~100 tok/s total under load (6 concurrent streams) |
| text, planner | creative mode | Qwen3.8-27B: ~24 tok/s; a 30 s shot plan ~65 s; prompts for 4 beats ~130 s with thinking |
| switch coding → creative | | ~4.5 min (262 s measured: Flash-Next out, planner 249 s, ComfyUI 10 s) |
| switch creative → coding | | ~4.5 min (266 s measured) |
| switch coding → coldcall | | ~30 s (29.7 s measured, voice engine load included) |
| FLUX.2 image, 12 steps, 1280x720 | ComfyUI | 29 s warm; ~65 s when FLUX must load first; ~100 s with a reference image after a swap |
| layer split, 4 layers at 640 | ComfyUI | ~165 s |
| SeedVR2-7B image upscale ×2 | ComfyUI | ~15 s warm |
| ComfyUI model-family swap (FLUX ↔ LTX ↔ SeedVR2 ↔ Qwen-Layered) | ComfyUI | 30–60 s |
| LTX-2.5 video, 3 s 768x512 | ComfyUI | ~56 s |
| LTX-2.5 image-to-video, ~5 s 1280x704 | ComfyUI | 83–132 s, 97 s average over 60 clips (the same with the GPU clock cap) |
| FLUX.2 keyframe with a reference image, 1280x704, in a batch | ComfyUI | 63–65 s each |
| `flux3-klein` keyframe with a reference image, 1280x704, in a batch | ComfyUI | 18 s each |
| `flux3-klein` edit of a keyframe (e.g. remove the characters for a clean background) | ComfyUI | 19 s each |
| `esrgan-anime` image ×2 (1280x704 → 2560x1408) | ComfyUI | ~2 s each |
| `remove_background` / `estimate_depth` / `inpaint_image(auto_mask)` on a 2560x1408 keyframe | ComfyUI | 1.3 / 0.9 / 2.7 s; a batch of 36 mixed jobs ran in 60 s (1.66 s a job: no idle gap). They never evict the image model |
| `generate_text(json_schema=..., images=[kf])` keyframe check | creative | 2–4 s (`reasoning_effort="none"`) |
| `generate_text(json_schema=...)` scene plan, 3 shots | creative | 31 s alone; 4 in parallel in 40 s |
| speech, IndexTTS-2.5 | ComfyUI | ~0.9 s per second of audio; ~53 s worker load on the first job |
| `esrgan-anime` video ×3 (1280x704 → 3840x2112), ~5 s clip | ComfyUI | 205–224 s (r9) |
| `esrgan-animevideo` video ×3, same clip (a little softer, the fast 4K path) | ComfyUI | 53–56 s (r11) |
| **a narrated anime film, 720p** | all | **~40 min of GPU per minute of film** (5 min: 60 keyframes 63 min + 60 clips ~2 h + narration and planning); 4K adds ~45 min per minute |
| **a 1-hour 2.5D anime film, 1080p (projected from the numbers above)** | all | **~7.5 h**: 525 keyframes 2.6 h, cut-out + depth + fill 0.7 h, upscales 0.3 h, face/pose variants ~0.7 h, ~10 % regenerations 0.3 h, 50 LTX hero shots 1.8 h, narration 0.7 h; planning and keyframe checks run on the planner beside ComfyUI |
| **a 10.5 min 2.5D anime film, 1080p, measured end to end (2026-10-25)** | all | **88 min of GPU (~8.4 min per minute of film; 1 h ≈ 8.4 h as run, ~7.6 h without wasted retries)**: planning 4.4 min (bible, outline, 42 scenes 4 at a time), narration 6.4, 84 keyframes + vision checks 47.7 (108 klein images at 23 s), 22 pose variants 7.1, 102 upscales + mattes + fills + depths 9.6, 4 LTX hero shots (~8 s, upscaled ×1.5 to 1080p) 12.6. Plus a 4.5 min switch to creative and ~12 min of compositing on the caller's CPU |
| **a narrated 2.5D anime film, 1080p** (keyframes animated by the caller: parallax, camera moves, effects; no video model) | all | **~11 min of GPU per minute of film** (9 min film: planning 36 min, narration 6, 78 keyframes 25, 78 backgrounds 25, upscales 5.5); the caller's matte, depth and compositing come on top. See lessons.md |
| SeedVR2-3B video upscale ×2 | ComfyUI | ~300 s for a 3 s clip, 5× slower than generating it: upscale finals only |

`GET /v1/mode` reports measured switch costs (`switch_costs_s`), and `eta_s` uses measured job durations
once real runs exist.

## Patterns

**Storyboard to video (one agent, MCP).**
1. `generate_text` to write the shot list and one FLUX prompt per keyframe.
2. `upload_file` the character sheet once. For speed use `generate_image(model="flux3-klein")` (18 s against 63 s);
   it pastes the reference into every image, so attach the sheet only to shots that show the character, and
   avoid "painterly", "watercolor" and "texture" in its prompts (it paints them literally as blotchy brush strokes and paper grain); say "smooth flat cel colours, crisp line art, no grain, no paper texture" instead.
3. Submit every keyframe as `generate_image(..., reference_images=[file_id], seed=S, wait_s=0)`.
4. `wait_job` each one; show the user; regenerate rejects with the same seed and an edited prompt.
5. Submit every shot as `generate_video(prompt, first_frame=A, last_frame=B, wait_s=0)`.
6. Upscale the approved shots last (`upscale_video`), in one batch. For anime, `model="esrgan-anime", scale=3`
   takes LTX's 1280x704 to 3840x2112 (4K width) with clean lines; `esrgan-animevideo` is ~4x faster and a little
   softer (the fast 4K path); SeedVR2 adds photographic texture to flat shading.

**2.5D storytelling: motion from stills, no video model** (~7.5 min of GPU per minute of film with these tools,
against ~40 with LTX for every shot; lessons.md has the benchmark).
1. Plan with `generate_text(json_schema=...)`: a world bible (era, places, palette, things that must never
   appear) and a shot list where every shot has a framing (wide, medium, close-up, establishing) and a pose.
2. Keyframes with `generate_image(model="flux3-klein")`. For references, use a head-and-shoulders bust of each
   character on a plain background (one klein image each), not a full sheet: klein copies the layout of its
   reference, and a bust gives identity without a pose. Pass only the references of the characters in that shot.
   Check each one with `generate_text(images=[kf], ...)`. A second pose for the same shot is a klein edit with
   the keyframe as image 1 ("image 1 exactly as it is ... only change: she lifts her head"); 18 s.
3. Per keyframe: `upscale_image(model="esrgan-anime", scale=2)`, then on the upscaled file
   `remove_background` (the character layer: `mask` + `cutout`), `estimate_depth` (the parallax map;
   near = white) and `inpaint_image(auto_mask="foreground")` (the clean background behind the characters).
   Reuse the upscale's output `file_id` as the input; nothing needs uploading. LaMa's fill is soft on big
   holes, which is fine behind a character that only sways; for big camera moves or reveals, use a
   `flux3-klein` edit instead ("image 1 with every person removed, same framing").
4. Animate on your side (camera moves, depth parallax, breathing, effects) and mux the narration from
   `generate_speech`. ~10 % hero shots can go to `generate_video` for real action.

**Bulk generation from a service (HTTP or SDK).** Use a `batch` key, P3, a webhook and an idempotency key
per item (for example `"<dataset>-<row>-v1"`). Submit the whole set; karspark spreads it over idle time.

**Long writing you may need to pause.** Submit it as a `text` job instead of a stream. Pause keeps the
partial text; resume continues it.

**Character consistency.** Up to 6 `reference_images` per FLUX job (face, outfit, style). For a recurring
character with a trained LoRA, pass it in `loras` as well.

## When something goes wrong

| you get | it means | do |
|---|---|---|
| `400` | a bad parameter; the message names it | fix it; never retry unchanged |
| `401` / `403` | a bad key, or a model or priority your tier can't use | don't retry; tell the user |
| `404` on a job | not yours, or wrong id | check the id; you only see your own jobs |
| `409` | the job's state doesn't allow it (e.g. resume a finished job) | `get_job` and act on its real state |
| `429` | rate or open-job limit | wait `Retry-After`, then retry |
| `502` / `503` | an engine failed or is restarting | retry with backoff; running jobs resume from their checkpoint by themselves |
| job `failed` | `error` says why | fix the input if it's yours; if it's an engine error, retry once, then report |
| job `paused`, `paused_by: system` | preempted, a mode switch, or paused to cool (thermal) | nothing; it resumes by itself |
| media queued, `status().mode.thermal_hold` set | the box is cooling between media jobs (hottest zone >= 80 C) | nothing; it starts when cool. Budget ~1 min of cooling per long video clip |
| job `paused`, `paused_by: user` | you or the owner paused it | `resume_job` when wanted |
| a stream goes quiet | waiting for a slot or a switch; keepalives keep it open | keep the read timeout at 10 min or more |

## A snippet for your project's CLAUDE.md / AGENTS.md

```markdown
## karspark (images, video, text on the DGX Spark)
- MCP server `karspark` (http://100.101.249.74:8080/mcp), key in `KARSPARK_API_KEY`. Playbook:
  docs/agents.md in the karspark repo (the MCP server also sends a summary when you connect).
- Use model "text". Upload references once and reuse the file_id. Submit all jobs first (wait_s=0),
  then wait_job each. Group work by model (images → layers → video → upscale). Draft small, upscale finals.
- Always pass idempotency_key. Report eta_s to the user instead of retrying. Videos are silent; sfx only.
```

2026-11-03 audio update: whisper-te-small-audit supports transcript-based retake editing and optional audio_word_timestamps. Experimental word timing requires acoustic validation. Core r27 startup retains the saved full mode when a stale engine remains, rather than adopting a healthy subset as a different mode.
