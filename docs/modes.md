# Modes

Core configures these modes in `config/modes.yaml`.

| mode | engines | purpose |
|---|---|---|
| `content` | `fish-drama-3:speech` + `comfyui:comfy` | narration, English/Telugu/Hindi transcription, speaker similarity, owner-only [IndicF5 pilot](../recipes/indicf5/README.md), images, LTX-2.5 video, layers, upscaling and utilities |
| `kardata` (default, validation candidate) | `mistral-5-nano:alzeo` | Mistral 5 Nano with a 1,048,576-token request window and 32 slots sharing one KV cache |
| `text` | `deepseek-v4.1-flash:tensorfold-mia` | owner-authorised DeepSeek V4.1 Flash requests |

The [Mia TensorFold recipe](../recipes/deepseek-v4.1-flash/README.md) has a 1,048,576-token window, including
generated output (default limit 131,072). Its four request slots share one KV cache, so long independent contexts can queue
before a slot is available. Use Chat Completions or Anthropic Messages. TensorFold does not implement
OpenAI Responses. The Salient recipe is available for a staged comparison or rollback.

Kardata starts on a cold boot. A core restart adopts healthy engines and preserves the active mode. Core
reattaches surviving media before dispatching new work. Fish and ComfyUI stay resident in content, but
share **one media GPU execution reservation**, including utilities and family loading. ComfyUI holds
one large family at a time. See [scheduler.md](scheduler.md).

The owner-only `voice_lora` job runs inside the ComfyUI recipe in content mode. Its worker exits
after each attempt. It shares the normal media reservation and can checkpoint for a thermal pause
or text transition. `indicf5-lora` retains its owner restriction independently of the transcription
and content memory gates. See the [single-job measurements](content-validation.md#indicf5-training-on-2026-12-16).

## Automatic text transition

1. The first authorised text request during content starts a **300-second grace period**. Additional
   requests join that countdown. Content continues during the grace; this is not a thermal cooldown.
2. After 300 seconds, no new media work starts. ComfyUI pauses at a supported sampler/stage boundary;
   Fish finishes its current short chunk. Encoding, decoding and other non-sampling operations may take
   additional time to reach a safe boundary. A chunk is not guaranteed to finish in 40 seconds.
3. Core stops the content engines, waits for available memory, loads DeepSeek V4.1 Flash and grants text slots.
   The grace period and model load are separate costs; five minutes is not a first-token guarantee.
4. Content jobs submitted during text remain queued. Text mode stays while text is queued or running,
   then holds for **1,800 seconds after the last completion**. Core then switches to content if media is queued
   or content was requested. Otherwise it returns to Kardata.
5. After 30 idle minutes in content, core returns to Kardata unless pinned. Queued or running media prevents this idle return.

Both `model="text"` and `model="deepseek-v4.1-flash"` mean DeepSeek V4.1 Flash and require an owner key or an explicit
`coding` permission. This applies equally to HTTP, async jobs, MCP and the SDK. Ordinary project keys
receive `403`; agents should plan with their own model.

Cancelling all waiting requests before switching begins cancels the automatic transition. A later
request starts a new grace period. Cancelling just the oldest request does not reset an existing
countdown while others remain. HTTP requests do not survive a core restart; submitted async jobs do.

Streaming APIs send keepalives while waiting. From Core r54, HTTP streams allow a 30-minute queue wait
and up to 30 minutes without model output. Non-streamed HTTP and MCP calls allow a 30-minute queue
wait and have a separate generation timeout. The SDK defaults to a 30-minute read timeout.
Client and proxy deadlines may end a request sooner. Use an async text job for durable work.

## Explicit control and failure

Once the [Nano candidate](../recipes/mistral-5-nano/README.md) is deployed, the owner can select it with
`POST /v1/mode {"mode":"kardata"}`. Wait for `mistral-5-nano` to show as loaded in `GET /v1/models`.
Use that explicit model with an owner or coding-authorised key. The `text` alias still selects DeepSeek.
DeepSeek and media requests wait in their queues until the owner leaves Kardata mode.

`POST /v1/mode {"mode":"text"}` (MCP `request_mode`) by an owner skips the grace, but still drains media
at safe boundaries. An explicit owner return to content can interrupt text after `stream_grace_s` (60 s).
Automatic returns never interrupt active text. Optional `hold_minutes` pins a mode, capped at 24 hours.
A content pin cannot defeat a waiting text request's five-minute transition. Other project keys cannot
enter text and cannot override its hold; a content request remains pending until the text session ends.

If loading fails, core retries each failed engine once, reports `mode.switch_error`, and requires an
explicit owner mode request to retry. It does not declare an incomplete target ready or reload in a loop.
Waiting text calls get a service error and durable text jobs fail with an explanation. Uncertain media
backends retain the GPU reservation until their termination is confirmed.

## Migration and release status

`coding` saved state maps to `text`; `creative`, `fish-speech` and `production-media` map to `content`.
Removed modes are rejected for new explicit requests. Jobs for inactive models fail with an explanation;
retained recipes and weights do not make those models callable. Legacy coldcall keys remain stored but
are unauthorised until the owner assigns a supported tier; they gain no text or mode-control privileges.

Coldcall/realtime routes, Qwen-27B planning, listening/audio-audit modes and the live test mode are retired
from the active service. Their weights and recipe records are retained. Audio checker recipes are inactive:
they do not fit into this release without a separate routing/memory review.

Content declares Fish **60 GiB** and ComfyUI **50 GiB** (110 GiB against the 115 GiB config ceiling),
with matching container RAM caps and no additional container swap. These are admission budgets, not a
measurement of CUDA use. Core serializes reservations and family preparation, frees the idle ComfyUI
family before Fish, and verifies available whole-box memory. The four-slot Fish recipe uses one
reservation for the whole compatible group; ComfyUI does not execute alongside that group. Between chunks, Fish returns transient CUDA
allocations and retains at most one prompt-prefix snapshot on the model device. See
[content-validation.md](content-validation.md) for tested inputs, measured peaks,
thermal behavior and the OOM incident that led to this policy. API maxima beyond that envelope are
not performance or memory guarantees. No H3 download or model replacement is part of this release.

`GET /v1/mode`, `/v1/status`, MCP `status` and `/ui` report the active mode, grace countdown, holds,
switch progress, engine errors and thermal holds. Follow the [release procedure](standard.md#release-procedure) from clean, published `main`.
Use `scripts/deploy.sh --check` for an audit without a restart. Obtain owner approval before a restart or model reload; an
existing approval for the deployment covers its planned transitions.

The deployment gate requires `content_memory_validated: true`. For a changed, unmeasured memory profile,
keep it false and use `scripts/deploy.sh --validate-content --allow-restart` only for approved live validation. Record
whole-box peaks and input limits in the registry, both recipe READMEs and the validation report before
promoting it. The flag is a release record, not a runtime memory monitor.

Transcription uses the same content engines and reservation. `transcription_validated` separately
controls project admission: false permits owner evaluation only, with `validation_only` in model
listings and 503 for other keys. It becomes true after recorded sample validation. Neither release flag
certifies every future transcript or word boundary; see [transcription.md](transcription.md).

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
