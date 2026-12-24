# karspark HTTP API

Base URL `http://100.101.249.74:8080`. Every route except `/health` and `/ui` needs a key:
`Authorization: Bearer <key>` (or `x-api-key`). Errors are OpenAI-shaped:
`{"error": {"message": "...", "type": "invalid_request_error"}}`. Every response carries `X-Request-Id`,
which matches the request log. A machine-readable schema is in [openapi.json](openapi.json) (`scripts/export-openapi.sh`); the
interactive version is at `/docs`.

| status | meaning |
|---|---|
| 400 | bad parameters (the message says which) |
| 401 / 403 | no or bad key / not allowed for your tier or key |
| 404 | no such job or file, or it isn't yours |
| 409 | the job's state doesn't allow that (e.g. resume a succeeded job) |
| 413 | upload larger than your tier allows |
| 429 | rate limit or open-job limit; honour `Retry-After` |
| 502 / 503 | the engine failed or is restarting; retry |

## Text (OpenAI / Anthropic compatible)

| route | notes |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat; `stream` supported |
| `POST /v1/completions` | OpenAI completions |
| `POST /v1/responses` | OpenAI Responses on compatible recipes such as Salient. The current TensorFold text recipe does not implement this route. |
| `POST /v1/messages` | Anthropic Messages; `stream` supported |
| `POST /v1/messages/count_tokens` | Anthropic |

- `model`: `text` (DeepSeek V4.1 Flash, owner/coding permission, grace + loading when in content), or a model name from `GET /v1/models`.
- Priority: header `X-Karspark-Priority: 0..3` or `P0..P3`, or a `priority` field (it is removed before the
  request reaches the engine). Echoed back in the `X-Karspark-Priority` response header.
- No `max_tokens` is added when omitted: the model runs until it stops or the context is full. A stream
  that starts repeating itself (the last 4000 characters are one block repeated 4+ times) ends with an
  error event; a text job fails with the same message and keeps its partial output. A non-streamed request
  returns `504` after 30 min.
- The body is otherwise passed through to TensorFold, including `tools`, `response_format`,
  `chat_template_kwargs` (`{"enable_thinking": true}`), and `reasoning_effort`. Each request can use up to
  1,048,576 tokens including the rendered prompt, reasoning, and answer. Four requests share KV memory. The server defaults to 131,072 output tokens.
- Streams start immediately and send keepalives (`: keepalive` comments, or Anthropic `ping` events) while
  waiting for a slot or a mode switch, and whenever the engine is silent for 15 s. From Core r54, a
  stream ends with an error after 30 minutes in the queue or 30 minutes without model output.
  Text, reasoning, and tool arguments reset the output timer. Disconnecting closes the upstream
  request and releases the slot.

## Jobs

### `POST /v1/jobs`

```jsonc
{
  "type": "image",                    // image | layers | video | studio_video | talking_video | upscale_image | upscale_video |
                                      // music | speech | transcription | speaker_similarity | voice_lora | remove_background |
                                      // depth | inpaint | text
  "model": "flux2-dev",               // optional: the type's default
  "priority": 2,                      // optional: your tier's default; capped at its ceiling
  "webhook": "https://...",           // optional: POSTed on succeeded/failed/cancelled/paused
  "idempotency_key": "...",           // optional (or the Idempotency-Key header)
  "wait": 30,                         // optional: hold the response up to N s (max 300) for the result
  // ...type-specific parameters and inputs (see integrating.md section 4)
}
```

Returns `201` with the job (`200` with the existing job for a repeated idempotency key). Parameters are
checked against the real graph builder at submit time, so mistakes are a `400` now, not a failed job later.

For local Drama 3 cloning, submit a `speech` job with `model: "fish-drama-3"`,
`text` (1–700 characters), `voice` (the uploaded recording's file ID) and
`voice_text` (its transcript, up to 4,000 characters). Use one job per chunk.
Upload the reference once and submit ready chunks together with `POST /v1/jobs/batch`. Fish can
decode four at a time when jobs share the same key, effective priority, reference file ID, exact
transcript, encoder and sampling settings. Smaller groups run one job at a time.

To design a new Drama 3 voice without a recording, omit `voice` and `voice_text` and optionally send
`voice_description` (1–500 characters of plain language, no `<|` tokens), for example
`{"type": "speech", "model": "fish-drama-3", "text": "Hey, you're late again.", "voice_description": "young American woman, mid-20s, warm, playful"}`.
The adapter puts the description in Drama 3's system turn. Without a description the model picks a voice.
A described voice changes with the seed and the wording, so render a 20–30 second clip once, keep it
as the voice's reference, and clone later lines from it with `voice` + `voice_text`. Inline tags such as
`[whisper]`, `[laughs]` or `[sighs]` in `text` direct delivery in both modes. Sending `voice_description`
with a reference, `voice_text` without one, or a built-in IndexTTS voice name is a `400`.
IndexTTS-2.5 remains the default speech model. Fish runs in content mode alongside ComfyUI.

#### Owner-only voice pilot (`voice_lora`)

Use the existing `POST /v1/jobs` endpoint. `indicf5-lora` is the default model for this
job type. Both training and audition require an owner key. Other keys receive 403, including
requests through the batch endpoint. `GET /v1/models` reports `owner_only: true` and
`validation_only: true` for the pilot. Check the [registry](registry.md) for deployment status.

```json
{
  "type": "voice_lora",
  "model": "indicf5-lora",
  "manifest": "file_1111111111111111",
  "clips": ["file_2222222222222222", "file_3333333333333333"],
  "seed": 24
}
```

Replace the example IDs with files from `POST /v1/files`. Supply one JSON manifest and 1–5,000 audio
file IDs in the exact order of the manifest’s `clips` rows. Core rejects inline data, URLs and paths
for this job type. The only optional model parameter is `seed`, an integer from 0 to 2,147,483,647.
Core picks and records a seed if omitted. Use the same seed for training and its later audition.
Core checks request fields and stages the files at submission. The worker validates the manifest,
ordering, WAV hashes, audio format and vocabulary during execution. Invalid content fails the job.

| Manifest `action` | Required inputs | Results |
| --- | --- | --- |
| `train` | Unique labelled 24 kHz mono PCM16 WAVs, a zero-based `reference` index and 1–8 `probes` | `report.json` and probe WAVs for the base and epochs 1, 3, 5 and 10 |
| `audition` | One reference WAV, `reference: 0`, a completed `adapter_job` ID, an `epoch` from 1 to 10 and 1–200 `targets` | `report.json` and paired WAVs for the base and selected epoch |

See the [IndicF5 recipe](../recipes/indicf5/README.md) for the private manifest format and limits.
During training, `progress.timing_11_50` reports mean seconds per update for updates 11–50 once
available. `progress.expected_compute_s` excludes future pauses, checkpoint writes and probe synthesis.
It differs from the queue’s `eta_s`. See the [measured training run](content-validation.md#indicf5-training-on-2026-12-16).

#### Instrumental music (`music`)

Submit a musical description with `POST /v1/jobs`. Both models run in content mode without file inputs.

```json
{"type":"music","model":"ace-music-v1-flash","prompt":"Sparse piano and a low electronic pulse under documentary narration","duration":35,"bpm":72,"keyscale":"D minor","seed":24}
```

| `model` | `duration` in seconds | Score input | Resume |
| --- | --- | --- | --- |
| [`acestep-v15-xl-base`](../recipes/acestep-v15-xl-base/README.md) (default) | 10–30 | None | Continues from the saved diffusion step |
| [`ace-music-v1-flash`](../recipes/ace-music-v1-flash/README.md) | 10–60 target | Optional `abc_score` | Restarts from the original seed |

The `prompt` is required and accepts 1–1,500 characters including some non-whitespace text.
Both models default to 25 seconds. Optional controls include `bpm` (integer, 30–300), `keyscale`
(such as `D minor` or `F# major`) and `seed` (unsigned 32-bit integer, default 0).

For Flash, `abc_score` accepts a 1–8,000 character string of inline ABC notation. Include a `K:`
header followed by at least one complete bar ending in `|`. See the [score example](../recipes/ace-music-v1-flash/README.md#request-an-instrumental).

Collect the 48 kHz stereo `music.wav` and `receipt.json` from the completed job’s `outputs`.
Flash writes 24-bit PCM and reports the actual length as `duration` in the receipt. It may differ
from `requested_duration`. Use the actual length for timeline placement.

#### Studio video (`studio_video`)

Upload the camera clip and a studio background image through `POST /v1/files`, then submit their file IDs.

```json
{"type":"studio_video","video":"file_camera","background":"file_studio","lighting_match":"auto","background_scale":1.15,"grade":"neutral"}
```

The default model is `rvm-mobilenetv3`. With `lighting_match: "auto"` (default), the worker adjusts
the recorded person's exposure and colour to suit the background. Use `"off"` to skip foreground
matching. `background_scale` is a number from 1 to 2 (default 1) that zooms the background around
its centre. The final `grade` can be `neutral` (default), `warm` or `cool`. Retrieve
`studio.mp4` from the completed job’s outputs. See the [studio recipe](../recipes/rvm-mobilenetv3/README.md).

#### Talking video (`talking_video`, model `ltx-2.5`)

Generates a clip from a speech file. The mouth, jaw, face and small head movements follow the audio,
including laughs, gasps and sighs. It uses LTX-2.5's own image+audio-to-video path: the uploaded audio is
encoded by LTX's audio VAE and frozen (a zero noise mask), so the model generates only the picture,
conditioned on that soundtrack. The MP4 carries the uploaded audio itself, cut from `audio_start` and
padded with silence to the clip. Videos from `video` jobs are still silent; this is the one job that
puts speech on a clip.

```jsonc
// keyframe + speech (+ optional last_frame: one stage with guides at frames 0 and -1)
{"type": "talking_video", "image": "<file_id>", "audio": "<file_id of the WAV>",
 "prompt": "Close-up of Ethan on the couch at night, he speaks softly to her, small nods",
 "speaker": "the bearded man", "size": "576x1024", "seed": 7}
// re-sync an existing clip (e.g. a silent LTX shot) to new audio: re-rendered between the clip's
// first frame and its frame at the end of the audio
{"type": "talking_video", "video": "<file_id of the MP4>", "audio": "<file_id>", "prompt": "..."}
```

| field | |
|---|---|
| `audio` (required) | the speech/sound file (WAV, MP3, …). Length = the audio after `audio_start` (or `duration`), rounded up to 8k+1 frames; at most 20 s |
| `image` or `video` (one required) | `image` is the keyframe (`last_frame` optional); `video` re-syncs that clip: the shot is re-rendered between its first frame and its frame at the end of the audio |
| `prompt` (required) | the shot, who speaks and how (laughing, whispering). LTX does not bind the audio to one face: say who talks |
| `speaker` | optional, ≤200 chars: appended as "Only <speaker> speaks …; anyone else listens with their mouth closed" |
| `size` | multiple of 64, default `576x1024` (9:16). A re-sync defaults to the clip's size rounded down to 64 |
| `fps` | 24 (a re-sync uses the clip's fps) |
| `audio_start`, `duration` | seconds; cut a longer recording without re-uploading |
| `frame_strength` | first + last frame guides (0.7) |

There is no `strength` or `mask`: re-noising a clip's own frames (0.6 to 1.0, with or without a lower-face
mask) kept its old mouth motion, so they are rejected. For a two-shot use `704x1280`; at `576x1024` the
named speaker barely articulated. The prompt sets the size of a laugh; the audio only times it.

### The job object

```jsonc
{
  "object": "job", "id": "job_3f9c...", "kind": "video", "model": "ltx-2.5",
  "state": "running",                 // queued | running | pausing | paused | preempting | cancelling
                                      // | succeeded | failed | cancelled
  "priority": 2, "priority_req": 1,   // effective (after the ceiling and aging) / as asked
  "project": "my-project", "created": 1792736000.1, "started": 1792736120.4, "finished": null,
  "artifacts_expired_at": null,        // Unix timestamp once retained files have been cleared
  "run_s": 41.2,                      // GPU time so far (paused time not counted)
  "progress": {"stage": "ltx-s1.0", "step": 5, "total": 8},
  "outputs": [{"file_id": "file_...", "name": "video_00001_.mp4", "mime": "video/mp4", "size": 2311042,
               "url": "/v1/files/file_.../content"}],
  "error": null, "preemptions": 0, "paused_by": null, "attempts": 1,
  "params": {...}, "eta_s": 95       // eta_s only while queued
}
```

`paused_by` is `user` (you or an owner paused it) or `system` (preempted, or the mode switched; it resumes
by itself). Text jobs: `outputs[0].text` holds the answer; `progress.partial_chars` and `progress.reasoning_chars` grow
while it runs. A text job that used its whole budget (your `max_tokens`, or the context) reasoning and wrote no answer
fails with that message; one stopped for looping says so.

Job inputs, outputs, and checkpoints expire by default 48 hours after the job finishes. The hourly
sweep sets `artifacts_expired_at` and removes the file records. The job response retains its status,
timings, and historical output metadata. Expired download links return 404. The IndicF5 adapter
weights live separately in the Spark model store. Its job output links cover reports and WAVs only.

| route | |
|---|---|
| `GET /v1/jobs?state=queued,running&type=video&limit=50&mine=true` | list (owner keys: `mine=false` for all projects) |
| `GET /v1/jobs/{id}` | one job |
| `GET /v1/jobs/{id}/wait?timeout=50` | long-poll until final or paused (max 300 s) |
| `GET /v1/jobs/{id}/stream` | SSE: `event: state` (job object), `event: progress` |
| `GET /v1/jobs/{id}/events` | timeline `[{t, state, actor, reason, data}]` |
| `POST /v1/jobs/{id}/pause` · `/resume` · `/cancel` | control |
| `PATCH /v1/jobs/{id}` `{"priority": 1}` | reprioritise |
| `POST /v1/jobs/cancel` `{"state": "queued", "type": "image"}` | bulk-cancel your jobs |

### `POST /v1/images/generations` (OpenAI SDK compatible)

This runs an `image` job and waits for it. It returns `{"created", "data": [{"b64_json", "url", "file_id",
"seed"}]}`, or `202` with the job list if it doesn't finish within `timeout` (default 300 s). It accepts
`n` (≤ 4), `size`, `response_format` (`b64_json` | `url`), `image` (a reference image) and the `image` job
parameters.

## Files

| route | |
|---|---|
| `POST /v1/files` | multipart field `file`, or JSON `{"name", "data": "<base64>"}` → `{"file_id", "url", "mime", "size", "expires"}` |
| `GET /v1/files` | your files, newest first |
| `GET /v1/files/{id}` · `/content` | metadata · bytes |
| `DELETE /v1/files/{id}` | delete |

Standalone uploads follow your tier's `retention_days`. Job output expiry is based on the job's
completion time and `job_artifact_days` in `config/scheduler.yaml`.

## Mode, status, models, usage

| route | |
|---|---|
| `GET /v1/mode` | `{current, since, switching, switch_reason, hold: {kind, ends_in_s} or null, pending, default, text_model, switch_costs_s, text_grace: {requested_at, switch_at, remaining_s} or null, family_settle_remaining_s, gpu_blocked_engines, switch_error, thermal_hold, idle_return_in_s}` |
| `POST /v1/mode` `{"mode", "hold_minutes"?}` | `200 active` · `202 switching` · `202 pending {retry_after, reason}` · `403` (coding without a coding key). Owner keys skip grace but drain media safely; project keys cannot enter text (see [modes.md](modes.md)) |
| `GET /v1/status` | mode, engines (state, loaded model family, load time, error), resources (memory, GPU), running jobs, text streams, queue depth by engine and priority |
| `GET /v1/queue?engine=` | dispatch order with `why` (priority, aging, fair share) and `eta_s`; other projects are anonymised |
| `GET /v1/models` | every model: capability, modes, loaded, `default_for` |
| `GET /v1/usage?since=` | requests, tokens and job counts (owner: per project) |


## Admin (owner keys)

| route | |
|---|---|
| `GET/POST /admin/keys` | list / create `{"name", "tier", "scopes"?}` (the secret is returned once) |
| `POST /admin/keys/{id}/rotate` · `/revoke`, `PATCH /admin/keys/{id}` `{"tier"}` | manage |
| `GET /admin/logs/requests?key=&model=&since=&status=&path=&limit=` | request log |
| `GET /admin/logs/requests/{request_id}` | one request with full bodies |
| `GET /admin/logs/scheduler?since=` | mode switches, preemptions, rate limits, key changes |
| `POST /admin/cleanup` | owner-only artifact sweep using the configured retention, with counts of expired jobs and files |
| `POST /admin/engines/{recipe}/restart` | restart an engine of the current mode |
| `GET /metrics` | Prometheus text |

## Atomic job batches

`POST /v1/jobs/batch` accepts `{"jobs":[<single-job body>, ...]}` and optional `Idempotency-Key` header
(or `idempotency_key` body field). Limit: 1..100 independent jobs, also bounded by the caller's remaining
open-job quota. No dependency references to future jobs are supported.

- 201: `{"object":"list","data":[<job>, ...]}` in input order, after atomic publication.
- 200: identical batch retry, same job IDs. 409: batch key reused with a different payload.
- 400: invalid item, including `jobs[index]` in the message; duplicate per-item keys are invalid.
- 403: a forbidden item, including text without coding permission. 429: aggregate quota exceeded.
- Validation or transactional storage failure publishes none of the **new** jobs. Per-item idempotency
  can reuse jobs that already exist; those jobs remain untouched by a failed batch.

Use file IDs to make retries byte-for-byte stable. Identical concurrent retries publish once. Single-job
submission and batch admission share validation, quotas and serialization.

## Scheduling fields

Queued jobs and queue rows include `eta_s` (nullable seconds until execution), `waiting_for` (nullable
object with `code`, `message` and optional mode/family/countdown), `required_mode`, `engine`, `family`.
Job list and individual views share the global media queue projection. Engine-filtered queue views still
account for other engines' work. Unknown runtime/load, thermal delay or text session makes ETA null.
Nonqueued snapshots may have null scheduling fields; user-paused jobs show `waiting_for.code=user`.
SSE state snapshots and webhooks carry the same fields, but may not include a fresh queue projection;
use GET job/queue for the current scheduling estimate.

`GET /v1/mode` additionally reports `text_grace` (`requested_at`, `switch_at`, `remaining_s`),
`family_settle_remaining_s`, `gpu_blocked_engines`, and nullable `switch_error`. `hold.kind=text` is the
30-minute text idle hold. `switching` stays set while draining/loading; a failed target is not marked ready.

## Two-mode and access migration

Only `content` (Fish + ComfyUI) and `text` (default, DeepSeek V4.1 Flash) are active. Both `model=text` and
`deepseek-v4.1-flash` require owner/coding permission on every text route, MCP call and async job. Ordinary
project text gets 403. An authorised request starts a five-minute grace in content; content continues,
then ComfyUI checkpoints or Fish completes its chunk before the model load. See [modes.md](modes.md).
An explicit owner POST mode skips grace while retaining safe media drain. Text idle return is 30 minutes.

Retired mode names return 404. Realtime `/v1/tts/stream` and `/v1/asr/stream` are no longer registered.
Dedicated native-audio audit/listening models and Qwen-27B are inactive. A retained recipe is not a callable
model. Retired coldcall keys fail authentication until explicitly assigned a supported tier by the owner.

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
