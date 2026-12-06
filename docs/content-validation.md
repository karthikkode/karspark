# Content-first release validation — 2026-11-09

Core r32, ComfyUI r16 and Fish r13 implement the two-mode service. The co-resident memory gate is
enabled from the corrected measurements below. The real text hold, automatic content return and final
health checks passed. Machine-readable results are recorded at [validation/2026-11-09-content.json](validation/2026-11-09-content.json).

## What the checks establish

- 84 core tests cover shared media execution, priority/fairness/aging, bounded family batching,
  idempotent atomic HTTP/MCP/SDK admission, access control, durable recovery and mode state.
- 26 CPU ComfyUI graph/spec cases validate input graphs. Three sampler comparisons check uninterrupted
  output against repeated pause/resume for Euler, Euler ancestral and rectified-flow ancestral sampling.
- CPU checks inside Fish r13 cover scratch cleanup on success/pause/cancel/failure, durable WAV resume,
  malformed reference audio and rejection above 180 seconds. They use neither GPU models nor Docker socket.
- Live content jobs exercise Fish beside ComfyUI, LTX/Fish cache handoffs, family replacements, utility
  jobs, mixed atomic batch retries, checkpoints and cancellation. The transition suite exercises the
  fixed five-minute grace with content continuing, Fish draining and Flash-Next serving both text names.
- The real 1,800-second hold, deployment adoption, saved timer and queued media recovery are verified
  separately from fake-clock tests. Scheduler event timestamps and final health are recorded below
  and in the JSON record; 39 output files from 34 successful media workloads passed ffprobe checks.

## Maya 2 Native candidate (2026-12-06)

ComfyUI r22 adds a per-job speech worker in the existing 50 GiB recipe. The 110 GiB total content
budget is unchanged. The candidate keeps `content_memory_validated: false` pending a live speech
job through core, a Maya-to-Fish handoff and a large ComfyUI-family-to-Maya handoff. Record peak
whole-box memory, worker exit, output WAV format and the engine OOM/restart counts. Use the approved
validation rollout in [modes.md](modes.md). A Hindi reference clip from the intended narrator is
needed for the production listening check.

Staging passed 126 core tests, the ComfyUI graph and sampler checks, five Maya CPU worker checks,
and the existing transcription and speaker-similarity checks. The candidate image instantiated
the converted ECAPA speaker weights on CPU. An offline asset check verified all 731 indexed tensors,
the bundled Hindi text normalizer, and Mimi's 24 kHz configuration. Live core, Fish and ComfyUI
stayed up during staging.

## Measurement method

The box has about 121.69 GiB unified memory. A separate SSH logger samples `/proc/meminfo`
(`MemTotal − MemAvailable`) and the hottest ACPI thermal zone once per second. Numbers below are
**whole-box memory**, not isolated engine GPU allocations; sampled peaks can miss brief spikes.
`run_s` is core's active job time, including family preparation but excluding queued/cooling time.
An explicit pause/resume can add attempts without being a failure retry. Container start/OOM state is
compared before and after the corrected workload suite. Output files are downloaded and probed with
ffprobe; format validation does not establish subjective speech/image/video quality.

## Workload measurements

Initial media coverage used core r30, Fish r10/r11 and ComfyUI r15/r16; those timings demonstrate feature
coverage, not proof that the later memory policy is safe. Final core r32/Fish r13 measurements follow:

| workload | active seconds | peak whole-box GiB | hottest ACPI °C |
|---|---:|---:|---:|
| LTX i2v 1280×704, 5 s, 24 fps, SFX | 125.95 | 98.12 | 85.0 |
| Fish FP32 reference 176.03 s, 700-character text after LTX cache eviction | 103.35 | 92.60 | 83.0 |
| Fish switch back to a different short reference | 8.08 | 59.59 | 82.5 |
| LTX 512×384, 2 s, user pause/resume | 47.35 | 96.42 | 79.2 |
| Fish 700-character chunk, user pause/resume with WAV reuse | 73.50 | 82.40 | 80.1 |
| Fish 700-character chunk, cancellation after chunk completion | 60.29 | 70.21 | 79.6 |
| Fish short narration during text grace | 6.10 | 59.99 | 77.6 |

The long reference is a synthetic 176.03-second WAV made by repeating a 9.26-second generated clip
19 times, with a 3,002-character transcript. It stresses allocation, not realistic long-form voice quality.
The public 1280×720 video request normalizes to 1280×704. The earlier corrected r31/r12 run also
passed with the long reference and short text (43.24 s, 93.52 GiB), then long text (85.43 s,
93.37 GiB). Fish r13 retains that memory cleanup and adds malformed-audio handling.

Other exercised paths: Klein 512²/4 steps (~11 s) and 1280×704/16 steps (~14 s), FLUX.2 1280×704/12 steps
(~76 s), IndexTTS reference generation (~42 s), ESRGAN 512²→2048² (~2 s), BiRefNet/DA3/LaMa at 2048²
(~2–4 s), video ESRGAN ×2 (~2 s), and SeedVR2-7B 512²→1024² (~12 s). Exact versions, job IDs, sample
counts and outputs belong to the JSON record. The Qwen layered case at 640/4 layers spans the sampler incident and repair: 38 attempts, ~471
active seconds and ~839 seconds from first start to finish, including the manual repair pause. Its
hottest zone reached **94.6 °C**. These totals are not a clean performance benchmark. The r16
continuation completed through two further thermal pause requests; its separate timing appears in
the JSON record.

## Live mode transition and restart evidence

All times below are **2026-11-09, IST (UTC+05:30)**. The test uses the configured wall-clock
300-second grace and 1,800-second hold without accelerating either timer.

| observation | time / result |
|---|---|
| First text demand | 16:25:50.225; fixed switch deadline 16:30:50.225 |
| Second text demand | Joined the same deadline; short Fish narration still completed during grace |
| Grace expired with Fish active | Core reported `text request grace expired`; Fish completed its chunk before unload |
| Flash ready | 16:36:20.723; both `text` and `qwen3.8-flash` jobs succeeded |
| Last text completion | 16:36:22.933; automatic return due at 17:06:22.933 |
| Normal deployment during hold | 16:39:05–16:39:48; 84 core tests, graph/sampler and Fish CPU checks passed |
| Deployment recovery | Same Flash container/start time, restarted core, same queued Klein job, hold deadline preserved within one second |
| Automatic return began | 17:06:23.636; 0.703 s after the full hold deadline |
| Content ready | 17:12:40.389; 376.8 s reload (Fish 361.6 s, ComfyUI 12.6 s) |
| Queued Klein / fresh Fish | Both succeeded on their first attempt; 10.31 s / 8.11 s active time |
| Malformed audio | Non-audio bytes rejected at admission; truncated WAV failed once with `invalid reference audio`; containers unchanged |
| Final health | Content ready, queue empty, no running jobs/blocked engines; core and both engines have no OOM flag and zero restarts |

The queued Klein request had priority P0 and remained queued throughout text mode, demonstrating that
media priority does not override the text idle hold. No extra text was sent during this observation.

## Incidents found and corrected

1. At about **15:36 IST**, the first long FP32 Fish reference with LTX cached reached **120.16 GiB**.
   Fish failed a CUDA allocation, core was OOM-killed and ComfyUI was affected. An automatic retry after
   losing the cached weights was not counted as a pass. Core now verifies idle ComfyUI eviction and waits
   up to 60 seconds for **60 GiB available whole-box memory** before fresh Fish synthesis. Failure leaves
   the job failed before inference; unconfirmed cache eviction/stop retains the shared GPU reservation.
2. The new preflight safely blocked one run because the older Fish process retained ~11 GiB temporary
   allocations. Fish r12/r13 disables reference caching and runs garbage collection/CUDA cache release
   before publishing success, pause, cancellation or failure. The corrected long-reference runs passed
   on the first attempt below the 115 GiB ceiling, without container restart/OOM.
3. The original thermal pause repeated a sampler step 36 times without advancing. ComfyUI r16 stores the
   completed step's latent and next step, preserving the seeded random draws. Repeated-pause CPU comparisons
   and a live layered job complete. Thermal cooling still dominates some sustained jobs.
4. A user Fish pause during memory preparation got “not running” before inference existed and was lost.
   Core r32 withdraws preparation on pause/cancel, resends commands that race accepted inference and lets
   cancellation override a previously acknowledged pause. Backend 409 is not stop confirmation.

## Operating envelope and limits

Keep Fish chunks at **1–700 characters**, with exact reference transcript (≤4,000 characters) and a
reference recording **≤180 seconds**. Prefer clean short voice references; the 176-second stress run
is not a recommendation to use long references. Fish finishes a chunk before yielding to text/thermal
requests; it cannot cool halfway through synthesis. Long/FP32 references add memory and time.

LTX 5-second 1280×704 clips and the image/helper sizes above were exercised. API maxima such as
20-second video or 4096² images are **not** validated performance/memory promises. Larger workloads,
other SeedVR variants and hours of sustained mixed load need workload-specific observation. Keep the
2200 MHz clock cap and thermal guard. A 94.6 °C layered run is a material thermal limitation, even when
checkpointing succeeds. The rollout validates execution and file structure; the owner's usage remains
the quality review for accent, cloning, image fidelity and motion.

Model loads cost minutes: the initial content load was ~341 s (Fish ~325 s, ComfyUI ~13 s); the
automatic return took 376.8 s (Fish 361.6 s, ComfyUI 12.6 s). The fixed
300-second grace does not include draining, stopping or loading Flash-Next. Content jobs wait during
text mode and its 30-minute idle hold, then wait for content to load. Clients should submit durable
jobs, reuse idempotency keys and read `waiting_for`/nullable ETA rather than setting short deadlines.
