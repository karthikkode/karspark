# Integrating a project with karspark

karspark is a black box. Your project sends work and gets results. It never thinks about GPUs, which
model is loaded, or queues. This page is the contract. Agents: [agents.md](agents.md) shows how to use it
efficiently.

## 1. Get a key

One key per project, never shared. The owner creates it:

```bash
scripts/karspark-keys create my-project standard      # tiers: critical | standard | batch (owner = the owner only)
```

The key is printed once. Put it in your project's secret store as `KARSPARK_API_KEY`. Send it as
`Authorization: Bearer <key>` (or `x-api-key`, for Anthropic SDKs). Base URL: `http://100.101.249.74:8080`.

| tier | highest priority | rate limits | open jobs | fair-share weight | use for |
|---|---|---|---|---|---|
| `owner` | P0 | none | 1000 | 8 | the owner's coding agent and tools |
| `critical` | P1 | 600 req/min, 2M tokens/min | 200 | 4 | projects whose results someone is waiting on |
| `standard` | P2 | 120 req/min, 500K tokens/min | 50 | 2 | normal projects |
| `batch` | P3 | 60 req/min, 200K tokens/min | 1000 | 1 | bulk, overnight, "whenever" work (can be preempted) |

## 2. Priorities

Every request has a priority, P0 (most urgent) to P3 (batch). Ask with `"priority": 0..3` on a job, or the
`X-Karspark-Priority` header on text calls. **You get at most your tier's ceiling.** Asking higher is
allowed and is capped. Every job reports `priority` (effective) and `priority_req` (what you asked).

- Work waiting too long moves up a class: P3 after 30 min, P2 after 10 min, P1 after 3 min. It never
  reaches P0. Nothing starves.
- Inside a class, projects share by tier weight. Your flood can't starve another project, and theirs can't
  starve yours.
- P0 and P1 work from `owner` and `critical` keys may **preempt** a running P3 job. The P3 job is paused
  and resumes first when the urgent work is done (at most 3 times per job).

## 3. Text: owner-authorised DeepSeek V4.1 Flash

Project agents do ordinary planning with their own model. Both `model="text"` and
`model="deepseek-v4.1-flash"` require an owner/coding permission and select DeepSeek V4.1 Flash on Mia TensorFold. Use
OpenAI Chat Completions or Anthropic Messages. The TensorFold recipe does not implement OpenAI Responses.
Ordinary project keys receive 403 on synchronous and async text paths.

An authorised request in content mode waits through one five-minute grace period, a safe media drain,
and model loading. Streaming responses send keepalives. Set client/proxy deadlines accordingly (SDK
read timeout defaults to 30 minutes). Non-streamed HTTP/MCP queue waits are bounded at 30 minutes;
generation has a separate timeout. Use `POST /v1/jobs {"type":"text", "prompt":"..."}` or MCP
`generate_text(as_job=true)` for work that must survive a disconnect/restart. Core adds no `max_tokens`
cap unless requested, and stops repetitive loops. The prompt and generated output share the model's
1,048,576-token limit, and concurrent requests share its KV cache. The Qwen 27B and Muse Glimmer planner
recipes have been removed from the repository.

## 4. Media: jobs

Media requests, including instrumental music, are **jobs**. Submit one, get an id, then collect the result.

```bash
curl -s $KS/v1/jobs -H "Authorization: Bearer $KEY" -H "Idempotency-Key: shot-12-v1" \
  -d '{"type": "image", "prompt": "...", "size": "832x1216", "priority": 2, "webhook": "https://my.app/hooks/ks"}'
# -> 201 {"id": "job_...", "state": "queued", "eta_s": 240, ...}
curl -s "$KS/v1/jobs/job_.../wait?timeout=50" -H "Authorization: Bearer $KEY"   # long-poll; repeat until final
curl -s $KS/v1/files/file_.../content -H "Authorization: Bearer $KEY" -o out.png
```

| `type` | default model | inputs | key parameters |
|---|---|---|---|
| `image` | `flux2-dev` (Turbo LoRA, 12 steps); `flux3-klein` (16 steps, ~3.5x faster) | `reference_images` (≤ 6) | `prompt`, `size` (WxH, ÷16), `loras`, `steps`, `seed`, `turbo` |
| `layers` | `qwen-image-layered` | `image` | `layers` (4), `prompt` (whole scene), `resolution` (640 or 1024) |
| `video` | `ltx-2.5` | `first_frame`, `last_frame` | `prompt`, `duration` (1–20 s), `size` (÷64, 1280x720), `fps`, `audio` (`none` default, or `sfx`) |
| `upscale_image` | `seedvr2-7b` | `image` | `model` (`seedvr2-7b-sharp`, `seedvr2-3b`, `flux2-refine`, `esrgan-anime`), `scale` (≤ 4) |
| `studio_video` | `rvm-mobilenetv3` | `video`, `background` (still image) | `lighting_match` accepts `auto` (default) or `off`. `background_scale` (1–2, default 1) zooms the background. `grade` is `neutral` (default), `warm` or `cool`. Produces `studio.mp4` with the recorded performance. [Input and output details](../recipes/rvm-mobilenetv3/README.md) |
| `talking_video` | `ltx-2.5` | `audio` (required), `image` (+ `last_frame`) or `video` (re-sync) | `prompt`, `speaker`, `size` (÷64, 576x1024), `fps`, `audio_start`, `duration` (≤ 20 s, default the audio). The MP4 carries the uploaded audio |
| `upscale_video` | `seedvr2-3b` | `video` | `model` (`seedvr2-7b`, `seedvr2-7b-sharp`, `esrgan-anime`: anime, `scale: 3` = 720p to 4K, clips < ~8 s; `esrgan-animevideo`: ~10x faster, softer), `scale` (≤ 4) |
| `speech` | `indextts-2.5` | `voice` (a 3–15 s clip to clone; optional) | `text` (≤ 20000 chars; blank line = paragraph), `voice` (`narrator-male` built in), `lang` (`EN` default, `ZH`, `JA`, `ES`, `FR`, `DE`, `KO`, `YUE`), `pause_ms` (600), `seed` |
| `music` | [`acestep-v15-xl-base`](../recipes/acestep-v15-xl-base/README.md) (default, 10–30 s) or [`ace-music-v1-flash`](../recipes/ace-music-v1-flash/README.md) (10–60 s target) | none | Required `prompt` (1–1,500 characters). Optional `duration` (default 25), `bpm` (30–300), `keyscale`, `seed` and, for Flash only, inline `abc_score` (1–8,000 characters). Collect `music.wav` and `receipt.json`. For Flash use the actual WAV length in the receipt. [Parameters](api.md#instrumental-music-music) |
| `transcription` | `indic-transcribe-core` | `audio` (required) | explicit `language=en` (English), `te` (Telugu/mixed English) or `hi` (Hindi/mixed English); outputs `transcript.txt/json` |
| `voice_lora` (owner only) | [`indicf5-lora`](../recipes/indicf5/README.md) | uploaded `manifest` file ID and 1–5,000 ordered `clips` file IDs | `seed` from 0 to 2,147,483,647. The manifest selects `train` or `audition`. Collect `report.json` and the WAVs. |
| `speaker_similarity` | `ecapa-voxceleb` | `reference` (one audio file), `takes` (1–500 audio files) | `labels` (one per take), `window_s` (1–10, default 3), `hop_s` (default 1.5). Outputs `speaker_similarity.json`: whole-take and window cosine scores ([guide](speaker-similarity.md)) |
| `remove_background` | `birefnet` | `image` | none. Outputs `mask` (white = subject) and `cutout` (RGBA) |
| `depth` | `da3-mono-large` | `image` | `resolution` (longest side the model sees, ÷14, default 1008). Outputs `depth` (near = white) and `sky` |
| `inpaint` | `lama` | `image`, `mask` (white = fill) | `auto_mask` (`foreground`: mask the subject itself instead of a `mask` input), `grow` (px, default 16) |
| `text` (owner/coding only) | `text` → DeepSeek V4.1 Flash. Use explicit `mistral-5-nano` in [Kardata mode](modes.md#explicit-control-and-failure). | `images` (forwarded to the text engine) | `prompt` or `messages`, `system`, `max_tokens`, `reasoning_effort`, `json_schema` (answer is JSON matching it) |

The inputs choose the video type. With no frames it's text-to-video; with `first_frame` it's
image-to-video; with `first_frame` + `last_frame` it's a first-to-last transition. Videos are **silent** by
default; `"audio": "sfx"` adds sound effects only, never music or voices.

**Inputs** normally accept a `file_id` (from `POST /v1/files`), a karspark file URL, or base64 (`data:`
URLs are fine). URLs elsewhere on the internet are never fetched. Upload once and reuse the `file_id`.

The [owner-only voice pilot](api.md#owner-only-voice-pilot-voice_lora) requires file IDs for every input.
Keep private labels in the manifest. Each training run is a single job, even for thousands of clips.
Select the epoch using development probes, then submit a separate audition using only one training
reference WAV and the held-out texts. Preserve the training job ID and seed. The pilot adds no public
speaker or `speech` model. Check `GET /v1/models` and the [registry](registry.md) before use.

**Collecting results**, best first:
1. a **webhook**. karspark POSTs `{"type": "job.succeeded", "job": {...}}` on succeeded, failed, cancelled
   and paused. It retries 3 times.
2. **long-poll** `GET /v1/jobs/{id}/wait?timeout=50`. Each call returns at once when the job ends.
3. **SSE** `GET /v1/jobs/{id}/stream`, which sends `state` and `progress` events.
4. polling `GET /v1/jobs/{id}` (every 5 s or more, please).

**`eta_s`** estimates seconds until execution, including the shared queue, measured family preparation
and mode switches. It can be null when durations, loads or thermal/text delays are unknown. `waiting_for`
is an object with `code` and `message`; `engine`, `family` and `required_mode` identify the needed resource.
The queue and job views use the same projection as the dispatcher.

### Atomic batches

`POST /v1/jobs/batch {"jobs":[{...single-job body...}, ...]}` accepts 1..100 ready independent jobs,
subject to the tier's **aggregate remaining open-job quota**. Use uploaded file IDs. It returns
`201 {"object":"list","data":[...jobs in input order...]}`; an identical retry with the same
`Idempotency-Key` returns 200 and the original IDs. A changed payload under that batch key returns 409.
Per-item `idempotency_key` may reuse an existing job; duplicate keys inside a batch are rejected.
Validation errors identify `jobs[index]`; validation/storage failure publishes none of the new jobs.

Batches are not dependency graphs. Submit images together, collect their outputs, then submit videos
that reference them. Single submits remain supported; core, not agents, chooses efficient ordering.

Download or move job outputs to project storage within 48 hours of completion by default. The job
response retains the result metadata after the hourly sweep and sets `artifacts_expired_at`.

### Fish Drama 3

The default speech model remains IndexTTS-2.5 for compatibility. Explicit `model="fish-drama-3"` requires
`text` (1..700 characters) and either `voice` (uploaded audio file ID) with its exact `voice_text`
(1..4000 characters) to clone, or neither: then optional `voice_description` (1..500 characters, e.g.
"young American woman, mid-20s, warm, playful") designs a new voice. A designed voice varies with seed and
wording; keep one 20–30 s clip per character and clone later lines from it. Submit one short chunk per job. Optional `temperature`, `top_p`, `top_k`, `epsilon_cutoff`, `fp32_encoder`
and a fixed unsigned 32-bit `seed` are forwarded to Fish. Temperature/top-p must be 0.1..1, top-k a
nonnegative integer, epsilon cutoff 0..1 exclusive of 1, and fp32_encoder boolean; bad values reject at
submission, including inside an atomic batch. Fish finishes the current chunk before yielding;
there is no mid-chunk pause. References are limited to 180 seconds. Fish can reuse encoded audio and
prefilled prompt rows across chunks with the same reference and transcript. Core frees idle ComfyUI
families before Fish work and verifies headroom.

Fish r21 can decode four ready jobs at a time when they share the same key, effective priority, uploaded
voice file ID, exact transcript, encoder precision and sampler settings. Upload the voice once and use
`POST /v1/jobs/batch` to make all ready narration chunks available together. Core does not wait to fill
a group, and fewer than four compatible jobs run one at a time. Seeds remain per job, but a seeded take
may change with its batch peers. Each job still owns its output and pause/cancel state. Transient CUDA
allocations are returned at completion.

## 5. Controlling your jobs

```
POST  /v1/jobs/{id}/pause      pauses at a supported boundary (Fish finishes its chunk)
POST  /v1/jobs/{id}/resume     resumes from saved state or restarts Flash music from its seed
POST  /v1/jobs/{id}/cancel     requests cancellation; confirmed after the backend stops
PATCH /v1/jobs/{id}            {"priority": 1}   (capped by your tier)
POST  /v1/jobs/cancel          {"state": "queued", "type": "video"}   bulk, your jobs only
GET   /v1/jobs/{id}/events     timeline: queued, started, paused by whom, preempted by which job, resumed
```

Only the key that created a job (or an owner key) can see or control it. Anything else gets 404.

## 6. Modes

**Kardata is the configured default.** It loads Mistral 5 Nano on cold boot and stays active until the owner
selects another mode. In content mode, Fish and ComfyUI share one media GPU slot. Core batches ComfyUI
families across projects, with bounded affinity, aging and fair share. **Text** loads DeepSeek V4.1 Flash.
During content, authorised DeepSeek requests start a five-minute grace. After the 30-minute text hold,
core switches to queued media or returns to Kardata if there is no content demand.

Owner `POST /v1/mode {"mode":"text"}` skips the grace but respects media drain/checkpoints. Other keys
cannot enter text or override its hold. `POST /v1/mode {"mode":"content"}` requests content; `hold_minutes`
may pin a requested mode. See [modes.md](modes.md) for failure recovery and release gates.

Coldcall, realtime ASR/TTS, Qwen-27B planning and dedicated audio-audit/listening modes are retired from
the active configuration. Retained weights/recipes are not advertised as callable models. Retired
coldcall keys need an owner-assigned supported tier before use; they gain no additional permission.

## 7. Do / don't

- **Do** send an `Idempotency-Key` header on every job, so a retry after a timeout or Wi-Fi drop never
  makes a duplicate. The same key returns the same job.
- **Do** fix your `seed` when you need reproducible results. Music defaults to seed 0.
  Resuming a paused Flash music job repeats generation from the original seed.
- **Do** use `batch` keys for bulk work. It runs whenever the GPU is free and steps aside for urgent work.
- **Do** handle `429` (back off for `Retry-After`) and `503` text errors (the engine is restarting; retry).
- **Don't** poll faster than every 5 s, or open a new SSE stream per second.
- **Don't** call local text for planning with a media project key; both text names require coding permission.
- **Don't** expect files forever. Outputs are kept for your tier's retention (7 days for standard).
  Download what you keep.

## 8. MCP (agents)

Agents connect to `http://100.101.249.74:8080/mcp` (Streamable HTTP) with the same key, and get tools for
everything above plus live status. Setup for opencode and Claude Code: [mcp.md](mcp.md).

## 9. Python

`clients/python` is a small SDK (`pip install ./clients/python`, import `karspark_client`):
`Karspark().image("...").wait().save("out.png")`. See [its README](../clients/python/README.md).

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.

ComfyUI r34 also supports owner-only `indic-speak-lora` auditions with paired Vocos and SNAC outputs. See [sampler profiles](../recipes/speech-adapters/README.md#indic-speak-sampler-comparison).

### Eight-pass speech experiments

ComfyUI r35 supports optional manifest field `experiment` for owner-only Indic-Speak and Svara
training and audition. Select `attention32` for attention at rank 32 and peak LR 0.0001, or
`expanded64` for rank 64 attention plus gate, up and down projections at peak LR 0.00005.
Both save eight epoch checkpoints and read probes at epochs 2, 4, 6 and 8. The default
four-pass training schedule is unchanged. Match the experiment and seed for audition.
Svara uses only the SNAC decoder. Combined memory validation remains pending.

In ComfyUI r36, owner-only Indic-Speak audition manifests accept optional numeric
`strength` from 0 to 1.25. The default 1 preserves the trained adapter. Zero bypasses
its contribution and values above 1 amplify it. The worker scales each projection's
LoRA residual once and records the setting in report.json. Stored weights stay unchanged.
