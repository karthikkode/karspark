# Content release validation

## Pending content validation

**The 2026-12-16 candidate uses core r51, ComfyUI r32 and Fish r21.**
The [owner-only adapter pilot](../recipes/indicf5/README.md) completed an isolated training job.
The broader mixed-workload check remains open.

**The 2026-12-15 baseline was core r50, ComfyUI r31 and Fish r21.**
The [registry](registry.md) records the comparison with commit `b440119`. Use
`scripts/deploy.sh --check` to check for drift and follow the [deployment standard](standard.md).

The declared budget is 110 GiB. [modes.yaml](../config/modes.yaml) keeps
`content_memory_validated: false` until the current engines have measured whole-box peaks and input
limits across mixed workloads and handoffs. The [December 5 check](#2026-12-05-fish-r21-co-resident-release)
covered core r39, ComfyUI r21 and Fish r21. The music and studio measurements below each
cover a specific workload on the indicated versions. See [modes.md](modes.md) for the rollout rules.

On December 12, [ACE Music v1 Flash](../recipes/ace-music-v1-flash/README.md) ran through
core r50 and ComfyUI r31 with Fish r21 resident. Two prompts with ABC scores and two without
each returned 1,843,200 frames of stereo PCM24 at 48 kHz (38.4 s). Worker time ranged from
87.44 to 96.34 s and peak PyTorch CUDA allocation reached 4.75 GiB. See the
[render measurements](validation/2026-12-12-ace-music-flash.json).
The service returned to idle with both engines ready. The 30 GiB admission check remains in
place. Whole-host peak use, live pause and replay, and the broader release gate remain open.

On December 12, a 25 s ACE-Step music job ran in 80.51 s on core r49 and ComfyUI r30 with Fish r21 resident. Eight distinct core telemetry samples during execution recorded up to 72.7 GiB of host memory use and 64.3 °C in the hottest thermal zone. The broader mixed-workload gate remains pending. [Music trial](../recipes/acestep-v15-xl-base/README.md).

Core r46, Fish r21 and ComfyUI r27 passed five studio-video jobs through core, including an
18.22 s phone recording and the same trimmed take in two furnished studios. All five outputs
preserved source video presentation times and AAC packet timing and payload. During these
jobs, 41 host samples recorded up to 58.95 GiB used with Fish and a downloader resident.
The wider co-resident content workload suite remains pending. See the
[studio release check](../recipes/rvm-mobilenetv3/README.md#automatic-matching-on-phone-footage).

## IndicF5 training on 2026-12-16

The Spark ran commit `ca19f7bbeaecab271ecc6fcf0bdc88df90a9d35c`. The candidate passed 159 core
tests and the release image checks, including CPU gradient and recovery tests. The GPU worker
checked seeded synthesis with the untuned model and the zero adapter before and after reload.
An owner job completed all 1,660 updates, ten adapter saves and 20 probe recordings in a single
attempt. No live pause or failover was exercised.

| Measure | Observed |
|---|---:|
| Update loop, synchronized after each optimizer step | 1,306.98 s |
| Updates 11–50, mean | 0.796 s |
| Job including loading, verification, saves and generation | 1,398.21 s |
| Peak allocated by PyTorch | 9.151 GiB |
| Highest sampled whole-box use with Fish resident | 69.7 GiB |
| Highest sampled ACPI temperature | 87.9 °C |

Core supplied 134 status samples about ten seconds apart with an 81-second gap. Peaks between
samples can be higher. This measurement covers the [rank-32 recipe](../recipes/indicf5/README.md)
at 9,600 padded frames per batch with up to 24 examples. No private IDs, speech, transcripts,
model deltas or individual output scores are included in this record.

## Historical release on 2026-11-09

Core r32, ComfyUI r16 and Fish r13 passed the co-resident memory check after the corrections
described below. The real text hold, automatic content return and final health checks passed.
[Machine-readable results](validation/2026-11-09-content.json) cover that release.

### What the checks established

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

### Measurement method

The box has about 121.69 GiB unified memory. A separate SSH logger samples `/proc/meminfo`
(`MemTotal − MemAvailable`) and the hottest ACPI thermal zone once per second. Numbers below are
**whole-box memory**, not isolated engine GPU allocations; sampled peaks can miss brief spikes.
`run_s` is core's active job time, including family preparation but excluding queued/cooling time.
An explicit pause/resume can add attempts without being a failure retry. Container start/OOM state is
compared before and after the corrected workload suite. Output files are downloaded and probed with
ffprobe; format validation does not establish subjective speech/image/video quality.

### Workload measurements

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

### Live mode transition and restart evidence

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

### Incidents found and corrected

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

### Operating envelope and limits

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

## Fish reference-cache follow-up (2026-12-05)

Core r38 adopted the live ComfyUI r21 container when Fish r17 was deployed. Through core, four
84.32-second BF16-reference jobs reached EOS and each matched its r14 take's duration and samples.
The three cache hits prefilled 141–147 rows in 0.30–0.31 s. Fish reported 46.2 GiB peak allocated
GPU memory during semantic generation, up from 46.0 GiB. The `60 GiB` admission budget remains
in force. See the [matched timings](../recipes/fish-drama-3/README.md#reference-cache-benchmark).

## 2026-12-05 Fish four-lane candidate

An offline r20 test container ran the pinned Drama 3 checkpoint beside the unchanged ComfyUI
container. Its supervisor yielded the GPU to live work, and neither timed run overlapped a production
job. The 12-chunk benchmark used one 84.32-second BF16-encoded reference, seed 11 for each job,
FP8 experts, the r17 prefix cache and the FP32 waveform codec. The first baseline WAV also matched
the previous deployed r17 take byte for byte.

The timing includes reference encoding, prefill and writing all WAVs but excludes checkpoint load
and graph setup. Single-lane wall time was 394.01 s, and three four-lane batches took 170.80 s.
Peak CUDA allocations/reservations for those batches were 54.02/56.77 GiB (52.15/54.83 GiB solo).
Paired corpus WER was 6.34% vs 6.23%, ECAPA mean was 0.897 vs 0.896, no lane reached its frame cap,
and no new ending, silence, repeat or duration outliers were detected. The deployed r17 engine was
restored. This offline comparison did not test live r21 jobs, simultaneous ComfyUI inference or
maximum-length references. The gate was kept false until the live handoff check below.

## 2026-12-05 Fish r21 co-resident release

Core `karspark/core:0.1.0-r39` served Fish `karspark/fish-drama-3:3.0.0-r21` with four slots
and a 60 GiB budget. The original `karspark/comfyui:0.42.4-r21` container stayed resident with one
slot and a 50 GiB budget and was never restarted. Core serializes GPU work across engines. This
tests **co-residency and handoffs**, not simultaneous Fish and ComfyUI inference. The
[JSON record](validation/2026-12-05-fish-r21-content.json) contains job times, output probes, image
and container identities, and sample counts.

The owner-approved `--validate-content` run first submitted four ready PrepNavi chapter 3 chunks
(`c3-01`–`c3-04`) in one request using the same uploaded 84.32-second BF16-encoded voice reference,
exact transcript, sampler settings and seed 11 per job. That captured the four-lane CUDA graphs
before ComfyUI ran. Klein's PNG fed both ESRGAN and LTX. A second four-job group ran after LTX,
exercising eviction of its cached family and the existing 60 GiB available-memory preflight.
Both engines stayed resident throughout. Fish startup took 340.8 s and peaked at
71.72 GiB and 69.8 °C separately.

| Workload | Active seconds | Peak whole-box GiB | Hottest ACPI °C |
|---|---:|---:|---:|
| Fish four-lane, first group (includes graph capture) | 59.68 | 65.94 | 73.0 |
| FLUX 3 Klein, 1344×768, 16 steps | 15.35 | 65.89 | 79.0 |
| ESRGAN Anime ×2, 2688×1536 | 2.85 | 65.78 | 69.7 |
| LTX-2.5 i2v, 1280×704, 5 s requested, 24 fps, SFX | 127.60 | 97.33 | 83.8 |
| Fish four-lane, after LTX cache eviction | 73.36 | 84.02 | 76.5 |

The workload window took 340.7 s and peaked at **97.33 GiB and 83.8 °C** across
341 one-second samples, including handoffs. Memory is `MemTotal − MemAvailable`,
not per-engine CUDA memory. No other jobs ran during the workload window. No job retried and no
validation container exited, was OOM-killed or restarted during the run. A client long-poll timed
out during LTX, but polling the original job confirmed its first-attempt success. Fish logged
four-lane graph capture in 1.62 s. Both groups had four
overlapping jobs with start spreads below 1 ms. Both PNGs, the MP4 with video and SFX audio, and
all eight WAVs decoded successfully. The PNGs were nonblank and distinct LTX frames showed motion.
The validation removed the registered uploads/outputs and the test jobs' working copies.

This check supports the 60/50 GiB release budgets for the tested workload and reference.
It does not extend the four-lane memory evidence to maximum-length or FP32-encoded references,
longer video, or sustained mixed loads. One-second sampling may miss transient spikes. Seeded
waveforms can change with batch peers. The owner listened to the earlier paired benchmark;
the live run checked execution and output integrity, not subjective quality.

With `content_memory_validated: true` for that pairing, a normal `scripts/deploy.sh` restarted core and
adopted both engine containers unchanged. The 127 core tests, 46 ComfyUI CPU checks and the Fish,
transcription and speaker adapter lifecycle checks passed. A fresh atomic PrepNavi submission
showed all four Fish jobs running in the same `/v1/status` response. Their start times were within
0.36 ms, all four overlapped for 52.39 s, and every WAV decoded with no saturated PCM samples.
This final speech check peaked at 64.00 GiB and 72.8 °C. The live MCP initialization returned the
four-way batching instructions. Across both phases, all 17 Karspark test files and the working
copies in the 15 test job directories were removed. No other project's jobs were cancelled.

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
