# Scheduler

One asyncio scheduler owns admission and mode transitions. Pure policy functions in
`core/karspark/policy.py` take state and a clock; tests use fake engines and a fake clock. Settings live
in `config/scheduler.yaml`, `config/modes.yaml` and `config/tiers.yaml`.

## One GPU queue across media engines

Fish and ComfyUI are separate resident engines in content mode. Core routes by public model name,
then selects from a **shared media queue**. At most one media job executes, including lightweight
utilities, model-family eviction/loading, stop confirmation and failure recovery. A client disconnect
from a submit/wait call does not cancel an async job.

Normal ordering is:

1. P0 before P1 before P2 before P3, capped by tier (owner P0, critical P1, standard P2, batch P3).
2. Aging: P3 becomes P2 after 30 minutes and P2 becomes P1 after another 10 minutes. Aging never reaches
   P0. `age_after_s[1]` does not promote P1 into P0.
3. Weighted fair share between keys within a class (owner 8, critical 4, standard 2, batch 1). This is
   weighted **dispatch count**, not a promise of equal GPU seconds; long videos occupy longer turns.
4. Resumed jobs first within a key, then original creation order.

## Family batching without indefinite starvation

Only ComfyUI implements a family cache. Fish stays resident and keeps its own bounded reference and
prompt caches. It never receives ComfyUI's `/v1/free`.
Core verifies cache eviction before admitting a different large ComfyUI family; an unknown adopted
cache is evicted before new work, but never while reattaching an already-running job. Before a fresh
Fish chunk, core also evicts any idle ComfyUI family. It checks the adapter's acknowledgement and waits
up to 60 seconds for at least 60 GiB of whole-box available memory because ComfyUI unloads asynchronously.
If headroom is still insufficient, the job fails before synthesis starts. Fish returns transient CUDA
allocations after each chunk, keeping the next ComfyUI workload from inheriting a large allocator cache.
A failed or unacknowledged eviction stops and verifies every affected backend; an unconfirmed stop
keeps media blocked. Engine processes remain resident during successful cache handoffs. A user pause/cancel during memory
preparation prevents inference from starting; a command racing backend admission is sent to the
accepted run. Cancellation supersedes an earlier pause; a backend 409 is not a stop acknowledgement.

The [IndicF5 voice pilot](../recipes/indicf5/README.md) runs as its own ComfyUI family. A fresh
`voice_lora` attempt checks owner access at dispatch, evicts the previous family and waits up to
60 seconds for 50 GiB of available whole-box memory. Insufficient headroom fails the job before
the worker starts. See [the measured training workload](content-validation.md#indicf5-training-on-2026-12-16) for observed usage.
The job timeout is 21,600 seconds of active time. Queued and paused time is excluded.

- Compatible work in the winning priority class can go first: the resident family, small utilities,
  or work on the other resident engine. There is no required client submission order.
- A new family has a **120-second minimum residence while compatible work is available**. It is not an
  unconditional sleep. Outside this window normal priority takes precedence.
- When only a replacement family has work, wait up to **60 seconds after the previous family job
  finishes**, allowing late arrivals to use the resident weights. Fish jobs can fill that window.
- Family maximum waiting thresholds: **P1 300 s, P2 900 s, P3 2,700 s**, measured from queue entry, not from
  each tick or new arrival. An overdue ComfyUI job gets a turn ahead of ordinary new arrivals, even from
  another class. Earliest overdue deadline wins. P0 always takes precedence.

These thresholds apply to selection at a safe boundary, not guaranteed start deadlines: an executing
job, thermal hold, engine load, failed engine or the owner's text session can extend the wait. Text's
five-minute grace and 30-minute idle hold take precedence over media batching. Once the text hold expires,
queued media gets content mode before core returns to the Kardata default. While Kardata is active, only the
owner can change modes. See [modes.md](modes.md).

The older `affinity_skip_budget` setting applies to the generic `pick` helper, not the shared media
planner; time bounds now control media affinity.

## Pause, preemption and cancellation

P0/P1 work from a tier with `preempt: true` can pause a running P3 **checkpointable** job, at most three
times per job. Preemption works across media engines. Fish uses `pause: finish`: it is never interrupted
mid-chunk for a mode transition, priority preemption or thermal request. User pause/cancel is acknowledged
by Fish after the chunk finishes; a paused completed WAV is reused on resume.

| work | safe point / saved state |
|---|---|
| diffusion sampling | completed Euler step: updated latent, sigmas, seeded noise and next step index |
| [ACE-Step music](../recipes/acestep-v15-xl-base/README.md) | Saves a completed diffusion step. The worker exits before core releases the shared media reservation. |
| [ACE Music v1 Flash](../recipes/ace-music-v1-flash/README.md) | Checks for pause at progress updates. The worker exits and discards partial work. Resume restarts composition from the saved seed. |
| multi-stage graphs | completed stage output; non-sampling work reaches the next supported boundary |
| SeedVR2 video | temporal chunk boundary |
| Fish narration | completed short chunk; WAV and result are written durably |
| transcription | completed <=30-second source chunk; raw transcript is fsynced and reused on resume |
| speaker similarity | completed take (scores fsynced, reused on resume); the per-job worker exits before the job is final |
| `voice_lora` | Saves adapter and optimiser state at an update boundary when paused. During synthesis the worker checks between readings and reuses completed WAVs. The worker exits before the reservation is released. |
| async text | partial text; resume continues it, which is not a claim of token-identical regeneration |

Seeds are fixed at submission. Checkpoints and completed outputs are kept through a system pause;
user-paused jobs need explicit resume. A forced cancel after 120 seconds first stops the backend and
verifies it is gone. Losing a worker connection does not itself free the reservation. A stop that cannot
be confirmed blocks further media and appears as `gpu_blocked_engines`; the owner can explicitly recover
the mode. Failed idle engines similarly need explicit operator recovery rather than reload loops.

## Thermal guard

The hottest ACPI zone controls media admission: start below **80 C**, pause checkpointable jobs at
**92 C**, and resume once cool. Finish-only Fish chunks drain, then subsequent work waits. The clock cap
is still necessary: a temperature spike can outrun polling. See [lessons.md](lessons.md).

`mode.thermal_hold` contains `since`, `hottest_c`, `resume_below_c`. Thermal hold time is unknown, so ETA
is null rather than a fabricated zero. Completed sampler steps are saved before a thermal pause, so
resume makes progress instead of repeatedly evaluating the same hot step. Measured memory/thermal
limits and the corrected incidents are recorded in [content-validation.md](content-validation.md).

## Queue projections and observability

`GET /v1/queue` simulates the same policy as dispatch on a copied fair-share state and a shared timeline.
Filtering by engine happens **after** projection, so Fish work still contributes to a ComfyUI ETA.
`GET /v1/jobs/{id}` and list views use the same projection. Position is global within the media queue.
New submissions and unknown runtimes can change the projection.

Each queued job carries `required_mode`, `engine`, `family`, `waiting_for` and `eta_s` (estimated seconds
until execution, including measured family preparation). `waiting_for` is an object with a stable `code`
and a readable `message`; codes include `gpu`, `family`, `mode`, `text_grace`, `text`, `thermal`, `engine`,
`recovery`, `slot` and `user`. Extra fields identify the mode/family/countdown, never another project's
job ID. Queue/status views preserve project ownership filtering.

Duration estimates are EWMAs. Family preparation is measured through the first sampling step (including
encoding/eviction), not just disk I/O; it is separated from subsequent execution to avoid double counting.
Unknown durations, family loads, active text sessions, pending text transitions and failed engines can
make ETA null. `eta_s` is an estimate, not a reservation or SLA.

## Submission, persistence and recovery

`POST /v1/jobs/batch` publishes up to 100 ready independent jobs atomically after input/permission/quota
validation. A transaction stores rows and the optional batch retry manifest together. Failed validation
or storage publishes none of the new jobs. Per-item idempotency can reuse existing jobs. Duplicate item
keys are rejected; a batch key with a different payload gets 409. Limits still apply to the aggregate.
Single submits use the same preparation and serialized admission path.

### Four-lane Fish dispatch

With the r21 four-slot recipe, the selected Fish job can bring three already queued, compatible jobs
into the **same** media reservation. They must be fresh speech jobs under the same key and effective
priority class, using the same uploaded reference file, exact transcript and encoder/sampler settings.
Core never waits to fill a group. Described voices, smaller groups, retries and different settings
use the single-job path. Each lane has an independent seed, but batch composition can change the take.

Core performs the idle-family eviction and headroom check once at group admission. A pause or cancel
applies to one job, not the other lanes. The shared reservation remains held until every admitted
lane confirms it stopped; one cancelled lane cannot force-stop the engine while peers still need it.
Core checks each actual backend lane on restart before taking on new media. No other engine runs
alongside the group, including during preparation and recovery.

SQLite preserves jobs, durations and mode state. Startup reattaches surviving media before new dispatch,
checks unsupported models, and adopts matching recipe hashes. Synchronous text calls do not survive a
restart; durable text jobs re-establish their grace from queue entry. Jobs time out by running time;
paused/queued time does not count. Pausing or cancelling a text job waiting for a slot withdraws its
pending lease before publishing the new state; it cannot start later from a stale waiter.

Spark's hourly cleanup script expires artifacts from finished jobs after `job_artifact_days` (48
hours by default). Job history stays in SQLite, and standalone uploads follow their tier retention.
The sweep covers the IndicF5 job’s WAVs and report. Its adapter and resume state remain in the
model store under the training job ID. See [retention](logging.md#retention) for the manual sweep
and audit event.

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.

ComfyUI r34 also supports owner-only `indic-speak-lora` auditions with paired Vocos and SNAC outputs. See [sampler profiles](../recipes/speech-adapters/README.md#indic-speak-sampler-comparison).
