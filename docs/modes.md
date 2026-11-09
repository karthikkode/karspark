# Modes

Core has two active modes, configured in `config/modes.yaml`:

| mode | engines | purpose |
|---|---|---|
| `content` (default) | `fish-drama-3:speech` + `comfyui:comfy` | narration, images, LTX-2.5 video, layers, upscaling and utilities |
| `text` | `qwen3.8-flash:vllm-salient` | owner-authorised Flash-Next requests |

Content starts on a cold boot. A core restart adopts healthy engines and preserves the active mode; it
reattaches surviving media before dispatching new work. Fish and ComfyUI stay resident in content, but
share **one media GPU execution reservation**, including utilities and family loading. ComfyUI holds
one large family at a time. See [scheduler.md](scheduler.md).

## Automatic text transition

1. The first authorised text request during content starts a **300-second grace period**. Additional
   requests join that countdown. Content continues during the grace; this is not a thermal cooldown.
2. After 300 seconds, no new media work starts. ComfyUI pauses at a supported sampler/stage boundary;
   Fish finishes its current short chunk. Encoding, decoding and other non-sampling operations may take
   additional time to reach a safe boundary. A chunk is not guaranteed to finish in 40 seconds.
3. Core stops the content engines, waits for available memory, loads Flash-Next and grants text slots.
   The grace period and model load are separate costs; five minutes is not a first-token guarantee.
4. Content jobs submitted during text remain queued. Text mode stays while text is queued or running,
   then holds for **1,800 seconds after the last completion**. It returns to content even if no media is queued.

Both `model="text"` and `model="qwen3.8-flash"` mean Flash-Next and require an owner key or an explicit
`coding` permission. This applies equally to HTTP, async jobs, MCP and the SDK. Ordinary project keys
receive `403`; agents should plan with their own model.

Cancelling all waiting requests before switching begins cancels the automatic transition. A later
request starts a new grace period. Cancelling just the oldest request does not reset an existing
countdown while others remain. HTTP requests do not survive a core restart; submitted async jobs do.

Streaming APIs send keepalives while waiting. Non-streamed HTTP and MCP calls allow a 30-minute queue
wait; generation has its own timeout. The SDK defaults to a 30-minute read timeout. Client/proxy absolute
request deadlines may still apply: use an async text job for durable work.

## Explicit control and failure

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

The candidate content budgets are Fish **60 GiB** and ComfyUI **50 GiB** (110 GiB total against the
115 GiB config ceiling), with matching container RAM caps and no additional container swap. These are
**provisional limits, not measured combined peaks**. GPU allocations on unified memory must be checked
with whole-box telemetry; container caps alone are insufficient proof. Approved co-resident GPU validation
is required before normal use. No H3 download or model replacement is part of this release.

`GET /v1/mode`, `/v1/status`, MCP `status` and `/ui` report the active mode, grace countdown, holds,
switch progress, engine errors and thermal holds. The registry distinguishes the live release from this
candidate. Deployment uses `scripts/deploy.sh`, after tests and graph validation, with owner approval
before restarts/model reloads as required by AGENTS.md.

The release gate is `content_memory_validated: false` in modes.yaml. Normal `scripts/deploy.sh` refuses
before remote mutations while false. After owner approval, `scripts/deploy.sh --validate-content` deploys
the candidate specifically to measure it. Record combined peaks/input limits in registry and both recipe
READMEs before setting the flag true. Deploy now runs core tests and CPU graph validation itself.

## Approved measurement rollout

1. Read live health, queue, active work and labelled engine state without starting a second core. Capture
   existing job IDs; if necessary pause existing media through core so validation does not accidentally
   release a large backlog. Preserve which jobs were already user-paused.
2. With the owner's restart/model-load approval, run `scripts/deploy.sh --validate-content`. Tests and
   CPU graph checks run before installation. Use only the deployed core to request content and submit
   measured jobs; never launch a second Docker-socket-owning core as a smoke test.
3. Check cold startup and idle residency. Submit small Klein, Fish and short LTX jobs sequentially, then
   test Fish while LTX is cached, LTX while Fish is resident, family replacements, utilities, longer
   supported inputs and changing references. Watch whole-box memory/ACPI temperatures and engine events.
   Stop promotion if a workload OOMs or leaves inadequate headroom; record and correct its limits first.
4. Verify the automatic five-minute text grace, safe media drain, text response and idle content return.
   Check cancellation, restart adoption and queued job continuation through core. Record measurements in
   registry and both recipe READMEs. Restore only queues paused for this rollout, not prior user pauses.
5. Set `content_memory_validated: true` only after these measurements support the configured workloads.
   If validation fails, return through the repository/deploy workflow to the r29 baseline (`c9cf110`),
   with the old config and image tags; do not hand-edit deployed config or delete weights/state. Applying
   the baseline restarts core and may reload engines, so keep it within the approved maintenance window.
