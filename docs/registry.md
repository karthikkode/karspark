# Registry: what is on the Spark

Kardata is the default mode. The [Mistral 5 Nano recipe](../recipes/mistral-5-nano/README.md) sets a
1,048,576-token request window and 32 slots sharing one KV cache. The December 27 validation
of the 128K profile observed 32 concurrent short requests and a shared cache of 2,774,357 tokens.
The 1M profile needs a fresh cache measurement on the Spark.

Endpoint: **http://100.101.249.74:8080**. Core is the only public service; engines remain loopback-only.

## Core r54 text stream handling

Core r54 releases text slots when a client disconnects, including during a write to the client.
HTTP streams have separate 30-minute limits for queue wait and time without model output.
See [streaming behavior](api.md#text-openai--anthropic-compatible).

## DSpark validation candidate

The [DeepSeek recipe](../recipes/deepseek-v4.1-flash/README.md) enables speculative decoding
without spark-attic. It keeps the memory guard, native vision, four slots and the shared 1M pool.
Release `1af906e` passed the live audit. Median coding decode went from 28.6 to 55.5 tokens/s
and four concurrent coding requests reached 94.7 tokens/s combined. Single-request retrieval
passed at 1,048,348 input tokens. Minimum sampled available memory was 3.34 GiB during that run.
See the [DSpark benchmark and memory warning](../recipes/deepseek-v4.1-flash/README.md#dspark-benchmark-on-edgexpert-bd12).
The separate mixed content memory gate remains pending.

## December 22, 2026 · baseline without drafts

[DeepSeek V4.1 Flash 1214](../recipes/deepseek-v4.1-flash/README.md) · core r53, `deepseek-v4.1-flash:tensorfold-mia`, Mia EXL3 for research and coding, 115 GiB admission budget, four slots sharing 1,048,576 tokens, deployed through core from `2e01331`. The release audit matched the running text engine.
Four simultaneous code requests returned 512 generated tokens in 7.87 seconds total.
The [1,048,348-token retrieval probe](../recipes/deepseek-v4.1-flash/README.md#spark-observations-on-2026-12-22) passed in 889.2 seconds.
The combined content memory gate remains pending. Qwen is retained for rollback.

## Earlier candidate r52 and ComfyUI r33

The two owner-only speech adapters use the current 50 GiB media budget. Mixed memory validation remains pending.

## Earlier validation on 2026-12-16

Core r51 and ComfyUI r32 add the [owner-only IndicF5 pilot](../recipes/indicf5/README.md)
to the shared media slot. Fish stays at r21. The worker requires 50 GiB available before starting.
The release audit matched `ca19f7b` on the Spark. One ten-pass run took **23 min 18 s**
including probes, with 9.151 GiB peak PyTorch allocation. Whole-box usage sampled through
core reached 69.7 GiB. See [measurements](content-validation.md#indicf5-training-on-2026-12-16).
The 110 GiB combined budget and pending mixed-workload gate are unchanged.

## Baseline verified before the pilot

**Core r50, ComfyUI r31 and Fish r21 were running on `edgexpert-bd12` as a validation candidate.**
The read-only audit matched the installed service unit, all 16 configuration and recipe YAML files
and the running application sources, including the Fish patches, to commit `b440119`.
The running image IDs matched the corresponding local tags on the Spark. Commit `617b1f0` brought
that runtime into `main` without changing the service.

**The content memory check remains open.** [modes.yaml](../config/modes.yaml) still sets
`content_memory_validated: false`. The [December 5 handoff measurements](content-validation.md#2026-12-05-fish-r21-co-resident-release)
covered core r39, ComfyUI r21 and Fish r21. The [current candidate](content-validation.md#pending-content-validation)
needs its own mixed-workload measurements before normal deployment. Check for drift with
`scripts/deploy.sh --check` and follow the [deployment standard](standard.md).

| mode | recipes | declared budget |
|---|---|---|
| content | fish-drama-3:speech + comfyui:comfy | 60 + 50 = 110 GiB |
| text (default, owner or coding access) | deepseek-v4.1-flash:tensorfold-mia | 115 GiB |

The media container RAM limits match the declared budgets. CUDA can use additional unified memory.
All media workloads share one GPU reservation. Core frees the idle ComfyUI family before fresh Fish
inference and waits for 60 GiB of available whole-box memory. Fish releases transient allocations
between chunks. A failed eviction or uncertain backend stop blocks further media execution.

## Instrumental music (2026-12-12)

| Model | Recipe | Verified result | Memory |
| --- | --- | --- | --- |
| [ACE Music v1 Flash](../recipes/ace-music-v1-flash/README.md) | `comfyui:comfy` | Measured on core r50 and ComfyUI r31. Four 38.4 s cues took 87.44–96.34 s per worker with Fish r21 resident. Transformers BF16, drafter disabled. | Peak PyTorch CUDA allocation 4.75 GiB within the 50 GiB recipe. Whole-host peak unmeasured. |
| [ACE-Step 1.5 XL Base](../recipes/acestep-v15-xl-base/README.md) | `comfyui:comfy` | On core r49 and ComfyUI r30, a 25 s score took 80.51 s of job run time. A second 10 s recording supplied a percussion accent placed at 6.500 s in the narrated scene. | Worker peak CUDA allocation 12.03 GiB. The highest of eight whole-host samples during the job was 72.7 GiB with Fish resident. |

## Studio video (2026-12-10)

| Model | Recipe | Status | Memory |
|---|---|---|---|
| `rvm-mobilenetv3` | `comfyui:comfy` | Measured on core r46 and ComfyUI r27 with automatic foreground matching and centred background zoom. A 10.16 s 720p camera cut took 16.04–16.05 s on two studio backgrounds. The original 18.22 s phone take took 26.10 s. [Results and limits](../recipes/rvm-mobilenetv3/README.md#automatic-matching-on-phone-footage). | Shares the 50 GiB ComfyUI budget. Whole-host usage peaked at 58.95 GiB across 41 samples with Fish and a downloader resident. |

## Service history

The December 6 candidate targeted core r44, Fish r21 and ComfyUI r24. It supported Hindi,
English and Telugu in Indic-Transcribe Core. The November
release passed checks for the 30-minute text hold, deployment adoption and automatic return. Core
began returning at 17:06:23.636 IST and content was ready at 17:12:40.389 IST.
Queued Klein and fresh Fish work succeeded; final health showed an empty queue, no blocked engines
and zero container restarts. See [content-validation.md](content-validation.md) for results, incidents
and tested limits.

The first job artifact sweep on 2026-12-06 removed 14,103 job folders and 23,486 output file records.
Spark's user crontab runs [`cleanup-job-artifacts`](../spark-bin/cleanup-job-artifacts) every hour at
minute 40. It uses a 48-hour cutoff and preserves job records and analytics. See the
[owner cleanup route and retention policy](logging.md#retention).

## Flash-Next trials and promotion

The experimental `qwen3.8-flash:hibana-fast` recipe (110 GiB admission budget, four slots)
completed a sequential comparison against Salient. It uses a separate RadixArk checkpoint and
calibrated 3-bit copies. See the
[Flash-Next recipe README](../recipes/qwen3.8-flash/README.md) for the pins and trial status.
Experimental image `karspark/hibana:1.4.0-r3` compiles its FlashInfer kernels from the pinned CUDA
sources on first use. The upstream prebuilt kernel wheel timed out during transfers. First-load timing
includes compilation and warmup and is recorded separately from decode speed.
The [December 3 trial](../recipes/qwen3.8-flash/bench/2026-12-03-hibana-paired/SUMMARY.md) measured
339.6 s first load, 147.3 tok/s single-client greedy decode and 241.8 tok/s aggregate at four clients.
Both recipes passed all scored checks. The sampled technical-prose regression keeps the W3 recipe
experimental.

The retained `qwen3.8-flash:hibana-nvfp4` control uses the installed RadixArk checkpoint and calibrated 3-bit
trunk copies. It has a 115 GiB admission budget, a 262,144-token request window, and eight
slots sharing the KV pool. Its image carries the fixes for NVFP4 expert routing under CUDA graphs and
OpenCode chat compatibility. First-start FlashInfer compilation hit the memory guard with weights
loaded during the 64K trial. The CPU-only prewarm produced the reusable kernel cache.

The [December 4 max-effort coding trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-nvfp4/SUMMARY.md)
measured 110.2 tok/s median for Hibana W3, 95.3 tok/s for the prewarmed NVFP4 hybrid, and 44.1 tok/s
for Salient. Both Hibana recipes passed all 25 unit checks. W3 cleared 100 tok/s on all three tasks.
The hybrid cleared 100 tok/s on one task and reached readiness in 59.0 seconds with the cached kernel.

The [262K release trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-262k/SUMMARY.md) verified
262,144 total tokens twice on the default r2 profile. The engine loaded in 79.3 seconds and allocated
656,208 shared KV pages. Cached follow-ups measured median decode of 95.2 tok/s per session for two
near-full sessions and 63.1 tok/s for four half-window sessions. Eight cached 32K sessions measured
221.3 tok/s combined including first-token wait. The fifth half-window session caused one KV retraction,
and the third near-full session queued. OpenAI Responses requires a compatible recipe such as Salient.

The experimental `qwen3.8-flash:hibana-nvfp4-fp32` recipe (loopback port 10014) shares the
control's image, weights, context setting, and admission budget. FP32 Gated DeltaNet state used
CuTe prefill and reduced fresh 236K first-token time from 83.50 to 76.86 seconds. It passed the
262,144-token boundary and admitted one near-full and three half-window requests at a time on
the measured boot. The normal text preset uses INT8 state.
[Paired trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-fp32/SUMMARY.md)

The `qwen3.8-flash:hibana-nvfp4-abliterated` recipe on port 10019 uses the native Hibana NVFP4
image with 43 residual vectors at scale 0.5 on the single-pass target. It has the same 115 GiB
admission budget, eight slots, draft, vision, and 262,144-token setting as the NVFP4 control.
Its r4 image overlaps the shared expert and uses a specialized NVFP4 kernel for small decode and
verify batches. It measured 103.6 tok/s median (97.6–106.1) over six single-session coding
requests versus 90.1 tok/s on r1. It passed all 50 coding checks, the exact context boundary,
and the eight-session short-chat test.
[Small-batch NVFP4 trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-nvfp4-small-moe/SUMMARY.md)
· [Original abliteration trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-nvfp4-abliterated/SUMMARY.md)

Removed from the recipe catalog on December 4: `vllm-looped`, `vllm-looped-graph`,
`vllm-looped-mtp`, and `vllm-looped-titus`. Both 281 MB loop checkpoints were removed from the Spark.
The fastest two-pass recipes took 240–283 seconds
on the three matched coding tasks against 132 seconds on Hibana NVFP4. [Loop speed trial](../recipes/qwen3.8-flash/bench/2026-12-04-vllm-looped-speed/SUMMARY.md) · [Titus trial](../recipes/qwen3.8-flash/bench/2026-12-04-vllm-looped-titus/SUMMARY.md)

## Speaker similarity addition (2026-11-27, deployed)

`speaker_similarity` (core r38, ComfyUI r21) checks voice-clone takes against a reference voice with
SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb@0f99f2d0`, Apache-2.0, 83.2 MB safetensors).
It is a per-job worker in the existing ComfyUI recipe: content mode, no new mode, port or budget, no
model family (it never evicts a cached family) and its process exits before the job is final, so nothing
stays resident next to Fish. It waits for 4 GiB available before CUDA activation.

Deployed 2026-11-27 with `scripts/deploy.sh` (core r38, ComfyUI r21; Fish r14 adopted, content mode kept;
`content_memory_validated` left true because no declared budget changed). Core tests, graph checks and the
in-image CPU checks (SpeechBrain parity, decoding, lifecycle) passed first. Live measurements through core,
idle box: 3 takes (62 s of audio) 2.37 s run including worker start; PrepNavi chapter 1, 435 takes / 7,949 s
of audio in one job, **40.3 s**. Whole-box available memory fell by at most 2.8 GiB during the job
(65.7 → 62.9 GiB, 1 s samples) and returned afterwards; no worker process remained. GPU scores matched the
CPU offline run to 0.0001 (whole take) / 0.0013 (windows). The known bad take `c1-08-s37` scored lowest
(0.527, chapter median 0.886). Not yet measured: the job beside a large cached ComfyUI family (LTX)
inside the 50 GiB container cap. See [speaker-similarity.md](speaker-similarity.md).

## Talking video addition (2026-11-13)

`talking_video` (core r37, ComfyUI r20) drives LTX-2.5 with an uploaded speech file: LTX's own
image+audio-to-video path (`video_ltx2_3_ia2v` template, audio latent frozen). No new weights or memory;
it is the `ltx-2.5` family. ComfyUI r20 / core r37 removed the re-noise `strength`/`mask` re-sync, which
never re-synced. Tests on the Us & Mischief keyframes (2026-11-13, outputs in that project's
`05-clips/talking/`):

| case | result |
|---|---|
| S20 speech, keyframe, locked camera | best: mouth opens 2 frames after onset, closes in gaps; openness/audio correlation +0.53 |
| S20 re-sync of a silent LTX clip (first/last frame) | seed 2007 good (framing kept, correlation +0.46); seed 2009 (r20 smoke) ~0.9 s late and moving in the pause: re-roll seeds |
| S20 re-noise 0.6/0.9/1.0 ± mask | fail: old mouth motion kept (removed) |
| S21 laugh | laugh times to the audio within ~3 frames; its size follows the prompt, not the audio |
| S24 two-shot, 576x1024 | fail: speaker barely articulates |
| S24 two-shot, 704x1280 | only the named speaker's mouth moves; articulation coarse |

35–60 s per clip warm, 100–115 s with a cold LTX load.

The [Layout to Render trial](plans/layout-to-render.md) is planned. It would reuse the existing LTX-2.5
family with a gated 1.31 GB layout adapter in the ComfyUI recipe. Memory and INT8 compatibility are unmeasured.

## Transcription addition (2026-11-09)

Bodhan AI / AI4Bharat **Indic-Transcribe Core**, pinned to
`e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`, is downloaded under
`~/models/audio/indic-transcribe-core` and served on demand by the existing ComfyUI recipe. English
and Telugu/mixed English share the media reservation. No Whisper route or third mode was restored.
The trial validation uses 70 human-read public clips (782 s), exact preprocessing/chunk checks,
live checkpoint/cancel/error tests and ASR→LTX→Fish→ASR handoffs. Sampled whole-box peak: 96.02 GiB;
hottest zone: 67.8 C. This is sample validation for the owner's trial, not universal accuracy approval.
See [usage](transcription.md), [results and limits](transcription-validation.md) and
[selection/design](plans/transcription.md).

## Configured recipes and retained text fallback

| recipe | models | port | runtime | measurements / behavior |
|---|---|---|---|---|
| deepseek-v4.1-flash:tensorfold-mia | deepseek-v4.1-flash, alias text | 10024 | karspark/tensorfold-mia:1214-r1 | 115 GiB admission, four slots, shared 1,048,576 tokens, DSpark enabled |
| mistral-5-nano:alzeo | mistral-5-nano | 10025 | karspark/nano-gb10:1.70.0-r1 | [Kardata validation candidate](../recipes/mistral-5-nano/README.md). 110 GiB admission, 32 slots, 1,048,576 tokens per request. |
| qwen3.8-flash:hibana-nvfp4-abliterated | qwen3.8-flash (inactive, former r52) | 10019 | karspark/hibana-nvfp4-abliterated:1.4.0-r4 | 115 GiB budget, 262,144 tokens per request, eight slots, owner/coding access |
| fish-drama-3:speech | fish-drama-3 | 10054 | karspark/fish-drama-3:3.0.0-r21 | 60 GiB budget, four compatible lanes per group, finish-only chunks, four encoded references and one prefill snapshot, durable WAV/results; 1–700 text characters and reference ≤180 s, or no reference with optional `voice_description` |
| comfyui:comfy | FLUX.2, FLUX 3 Klein, Qwen layers, LTX-2.5, SeedVR2, ESRGAN, IndexTTS-2.5, BiRefNet, DA3, LaMa, Indic-Transcribe Core, ECAPA-TDNN, RVM MobileNetV3, ACE-Step XL Base, ACE Music v1 Flash and owner-only indicf5-lora, indic-speak-lora and svara-tts-v1-lora | 10020 | karspark/comfyui:0.42.4-r36 | 50 GiB budget, one family |

### Earlier content measurements

With an 84.32-second reference, r17 reused 2,176 prompt rows on hits and reduced warm prefill from
about 3.5 s to about 0.3 s. Fish logged 46.2 GiB peak GPU allocation during semantic generation
versus 46.0 GiB on r14. See the [matched four-job run](../recipes/fish-drama-3/README.md#reference-cache-benchmark).
The [batch-four trial](../engines/fish-drama-3/README.md#batched-decode-investigation) finished 12 takes
in 170.80 s vs 394.01 s solo (2.31×), with corpus WER 6.23% vs 6.34% and mean ECAPA 0.896 vs 0.897.
Batch-four peak CUDA allocation/reservation was 54.02/56.77 GiB with the 84.32 s reference.
The [Fish r21 and ComfyUI r21 handoff check](content-validation.md#2026-12-05-fish-r21-co-resident-release)
peaked at **97.33 GiB and 83.8 °C** with four Fish lanes and both engines resident. The
59.68 s first group and 73.36 s post-LTX group each served four PrepNavi speech chunks.
Core keeps the 60 GiB Fish and 50 GiB ComfyUI budgets and never executes the engines simultaneously.

Corrected r32/r13 co-resident measurements: LTX 1280×704, 5 s/24 fps with sound effects took 125.95 s
with 98.12 GiB whole-box peak; Fish with a 176.03-second FP32 reference and 700 characters took 103.35 s
with 92.60 GiB peak. Long-reference and reference-churn cases completed on their first attempt without
engine/core restart or OOM. Pause/resume, cancellation and grace-period content execution also passed.
Exact jobs, versions and transition evidence are recorded in the validation report.
Measurements sample whole-box `MemAvailable` and hottest ACPI thermal zone every second; brief peaks
can be missed. Older isolated-engine measurements remain historical and are not co-resident guarantees.

## Retained inactive recipes and history

Qwen-0.6B, realtime voice, Gemma listener, Whisper large-v3-turbo, Whisper Telugu
small and audio take comparison retain their recipes/weights but have no active mode. They are not
advertised or callable. No weights, keys or images were deleted during this migration. Coldcall keys
remain stored but unauthorised until the owner explicitly reassigns a supported tier.

Audio experiment records:
- Gemma: google/gemma-4-12B-it @ 43c9d014b231474fa7212dbb48a762566c2b255d, 40 GiB, port 10050,
  karspark/audio-listener:1.0.0-r2. Telugu timestamp proposals were unvalidated; do not apply as cuts.
- Whisper audit: openai/whisper-large-v3-turbo @ 41f01f3fe87f28c78e2fbf8b568835947dd65ed9,
  8 GiB, port 10051, karspark/whisper-audit:1.0.0-r4.
- Telugu small: vasista22/whisper-telugu-small @ 717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc,
  safely converted to safetensors, 4 GiB, port 10053. r4 handles Transformers 5 timestamp dictionaries;
  acoustic/word-boundary quality remains workload-dependent.
- Take comparison: existing facebook/w2v-bert-2.0 weights, 8 GiB, port 10052,
  karspark/audio-compare:1.0.0-r1. Candidate matching is experimental, not calibrated classification.
- Fish: fishaudio/drama-3 @ 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216,
  `~/models/audio/fish-drama-3`, 41,502,571,262 bytes; 25 files verified. r10 sampling defaults:
  temperature 0.7, top-p 1.0, top-k 0, epsilon cutoff 0.001; r13 retains these.

Historical media timings and recipe-specific checkpoints remain in recipe READMEs and lessons.md.
The clock cap was installed on 2026-10-24 after two hard power-offs; it and core's thermal guard remain
required. The legacy gateway was removed on 2026-10-23. Disk image inventory has not been re-audited;
no claim is made that only the current image tags remain on the box.

### Planner retirement

The Muse Glimmer and Qwen 27B planner recipes were removed from the repository on 2026-12-06 after
their earlier retirement from the service's modes. The December 15 audit confirmed both were absent
from the installed configuration. The audit did not check whether the weights below remain on disk.
The shared `vllm-salient` image also serves the retained Flash-Next baseline.

| Retired recipe | Former weights under `~/models/llm/` | Recorded disk usage |
|---|---|---:|
| `muse-glimmer-30b:vllm-dflash` | `muse-glimmer-30b-nvfp4` and `muse-glimmer-30b-assistant` | 27.8 GiB |
| `qwen3.8-27b:vllm` | `qwen3.8-27b-nvfp4` | 21.8 GiB |

## Weights on disk

| weights | dir | size | for |
|---|---|---|---|
| [`mistralai/NemoChonk-Nano-95B-A7B-Preview@8b1fcd46`](../recipes/mistral-5-nano/README.md) | `~/models/llm/mistral-5-nano` | 63.3 GB, eight files verified on 2026-12-27 | `mistral-5-nano:alzeo` |
| [`fishaudio/drama-3@78e5ab79`](../recipes/fish-drama-3/README.md) | `~/models/audio/fish-drama-3` | 41.50 GB in 25 verified files | `fish-drama-3:speech` |
| [`SJTU-TES/RobustVideoMatting@3c88b194`](../recipes/rvm-mobilenetv3/README.md) | `~/models/vision/rvm-mobilenetv3` | 15.13 MB converted safetensors | Studio video in `comfyui:comfy` |
| [`ACE-Music/ACE-Music-V1-Flash@24af681c`](../recipes/ace-music-v1-flash/README.md) | `~/models/audio/ace-music-v1-flash` | 13.67 GB in 22 verified files | Instrumental scoring with optional ABC notation. Includes the unused DSpark drafter. |
| `ACE-Music/acestep-v15-xl-base-diffusers@8f40447d` | `~/models/audio/acestep-v15-xl-base` | 11.52 GB in 23 verified runtime files | Instrumental score generation in content mode |
| `bodhan-ai/indic-transcribe-core@e083ab7d` | `~/models/audio/indic-transcribe-core` | 4.89 GB selected files | `comfyui:comfy` transcription worker |
| `nvidia/Qwen3.8-Flash-Next-NVFP4@fc694b54` | `~/models/llm/qwen3.8-flash-next-nvfp4` | 132.7 GB | `qwen3.8-flash:vllm-salient` |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225` | `~/models/llm/qwen3.8-flash-next-hibana-base` | 135.25 GB | Base checkpoint for all Hibana Flash-Next recipes |
| `yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad@5c4c62a6` | `~/models/llm/qwen3.8-flash-next-hibana-w3` | 50.91 GB | Required by the retained `qwen3.8-flash:hibana-nvfp4-abliterated` recipe for 3-bit trunk decode, and by all other Hibana Flash-Next recipes |
| `prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head@cd86f877` | `~/models/llm/qwen3.8-flash-next-hibana-draft` | 1.21 GB | Draft head for all Hibana Flash-Next recipes (verified and converted to safetensors) |
| `Qwen/Qwen3-0.6B@c1899de2` | `~/models/llm/qwen3-0.6b` | 1.5 GB | `qwen3-0.6b:vllm` |
| `black-forest-labs/FLUX.2-dev-NVFP4@142b87e7` (pure NVFP4) | `~/models/image/flux2-dev-nvfp4` | 21.0 GB | `flux2-dev` |
| `Comfy-Org/flux2-dev@ed33133c` (Mistral FP4 TE, Turbo LoRA v2, VAE) | `~/models/image/flux2-dev-comfy` | 15.4 GB | `flux2-dev`, `flux2-refine` |
| `Lightricks/LTX-2.5@49b093a3` (distilled int8-convrot, Gemma-4 12B int8 TE, VAEs, 2× upscaler) | `~/models/video/ltx-2.5` | 39.7 GB | `ltx-2.5` |
| `black-forest-labs/flux-3-image-klein-comfy@feef60b0` (NVFP4 diffusion model, `qwen3vl_4b` int8 TE, workflows; gated, licence accepted by the owner) | `~/models/image/flux3-klein-comfy` | 10.2 GB | `flux3-klein` |
| `Comfy-Org/Qwen-Image-Layered_ComfyUI@02130716` (fp8mixed transformer, layered VAE) | `~/models/image/qwen-image-layered-comfy` | 20.8 GB | `qwen-image-layered` |
| `Comfy-Org/Qwen-Image_ComfyUI@1f12b17b` (Qwen2.5-VL 7B fp8_scaled TE only) | `~/models/image/qwen-image-te` | 9.4 GB | `qwen-image-layered` |
| `Comfy-Org/SeedVR2@df488797` (7B fp16, 7B sharp int8, 3B fp16, VAE) | `~/models/image/seedvr2` | 32.1 GB | `seedvr2-*` |
| `IndexTeam/IndexTTS-2.5@c39ce5ba` (no emotion-text model) | `~/models/audio/indextts-2.5` | 4.3 GB | `indextts-2.5` |
| `facebook/w2v-bert-2.0@da985ba0` (safetensors only) | `~/models/audio/w2v-bert-2.0` | 2.3 GB | `indextts-2.5` |
| `ai4bharat/IndicF5@fb652a96` (gated, MIT on the card; DiT + bundled Vocos weights in `model.safetensors`) | `~/models/audio/indicf5` | 1.4 GB | Owner pilot via `comfyui:comfy`. Historical 2026-11-22 baseline was an ElevenLabs-voice clone ~0% CER, CAM++ 0.956 |
| `charactr/vocos-mel-24khz@0feb3fdd` (`config.yaml` only; the pickle was checked tensor-for-tensor identical to IndicF5's bundled vocoder, then deleted) | `~/models/audio/vocos-mel-24khz` | 4 KB | IndicF5 pilot decoder configuration |
| Private locally trained IndicF5 adapters | `~/models/audio/indicf5-adapters/<job-id>/` | About 40 MB per epoch plus recovery state | Owner auditions only |
| `SPRINGLab/SPRING_F5@7c9a18e6` (Apache-2.0, F5-TTS v1 Base 330M, 3,220 h Indic; the `model_170000.pt` pickle's `model_state_dict` and `ema_model_state_dict` saved as `checkpoints/model.safetensors` and `model_ema.safetensors` with a weights-only load, pickle deleted; vocoder from IndicF5) | `~/models/audio/spring-f5` | 2.6 GB | shelved (2026-11-22, Telugu trial; no recipe; still robotic by ear). The card's loader uses the raw weights (`use_ema=False`), which sounded choppy; EMA is smoother. Its vocab has no ZWNJ (U+200C maps to a space and splits words), so strip it from ref and gen text. Base is SWivid/F5-TTS, whose weights are CC BY-NC: check before commercial use. ElevenLabs-voice clone 0.0–0.6% CER, 68 s in 42–69 s, 3 GiB |
| `bodhan-ai/indic-speak@76e0814f` (gated, Indic Open Model License v1.0; 3.8B Llama-3.2 + SNAC quantizer + fine-tuned Vocos; `vocos/best.pt` EMA weights saved as `vocos/decoder.safetensors` + `decoder.json` with a weights-only load, pickle deleted) | `~/models/audio/indic-speak` | 6.4 GB | shelved (2026-11-22, Telugu trial; no recipe); built-in voices only, no cloning. A 35-min LoRA pilot on the user's voice rated 4/10 (robotic): its SNAC + fine-tuned Vocos path alone drops a real-voice round trip to CAM++ 0.75 |
| `hubertsiuzdak/snac_24khz@d73ad176` (MIT; pickle converted to `model.safetensors` with a weights-only load, pickle deleted) | `~/models/audio/snac-24khz` | 79 MB | shelved with Indic-Speak (2026-11-22; uses only its quantizer) |
| `speechbrain/spkrec-ecapa-voxceleb@0f99f2d0` (`embedding_model.ckpt` → `embedding_model.safetensors` by `scripts/convert-weights.sh … tensors`, pickle deleted; Apache-2.0) | `~/models/audio/ecapa-voxceleb` | 83.2 MB | `ecapa-voxceleb` speaker similarity (ComfyUI r21) |
| `funasr/campplus@e4b6ede7` (campplus_cn_common.bin) | `~/models/audio/campplus` | 28 MB | `indextts-2.5` |
| `nvidia/bigvgan_v2_22khz_80band_256x@633ff708` (generator only) | `~/models/audio/bigvgan-v2-22khz` | 449 MB | `indextts-2.5` |
| voice `narrator-male` = `IndexTeam/IndexTTS-2-Demo` space `examples/voice_05.wav` @ `b01840e8`, mono, −7 dB | `~/models/audio/indextts-voices` | 1.5 MB | `indextts-2.5` |
| RealESRGAN x4plus anime 6B (GitHub v0.2.2.4 → safetensors, `scripts/fetch-pth.sh`) | `~/models/image/upscale-gan` | 18 MB | `esrgan-anime`, `flux2-refine` |
| realesr-animevideov3 (GitHub v0.2.5.0, sha256 b8a83768…, → safetensors) | `~/models/image/upscale-gan` | 2.4 MB | `esrgan-animevideo` |
| `Comfy-Org/BiRefNet@25511f87` (`birefnet.safetensors`, MIT) | `~/models/vision/birefnet` | 444 MB | `birefnet` |
| `Comfy-Org/Depth-Anything-3@1aaeea51` (`depth_anything_3_mono_large.safetensors`, Apache-2.0) | `~/models/vision/depth-anything-3` | 1.34 GB | `da3-mono-large` |
| `fashn-ai/LaMa@da55aaf9` (`big-lama.pt` → safetensors by `scripts/convert-weights.sh`, Apache-2.0) | `~/models/image/lama` | 204 MB | `lama` |

## Images and build sources

[`scripts/build-images.sh`](../scripts/build-images.sh) records the build tags and dependencies.

| Image | Build source |
|---|---|
| Nano GB10 r1 | [Alzeo v1.70.0 build](../engines/nano-gb10/Dockerfile) with pinned engine and CUDA images |
| Core r52 | [Core Dockerfile](../core/Dockerfile) and the shared [workflow builder](../engines/comfyui/adapter/workflows.py) |
| Fish r21 | [Fish Dockerfile](../engines/fish-drama-3/Dockerfile), pinned upstream source and Triton from ComfyUI r21 |
| ComfyUI r33 | [ACE Music and IndicF5 Dockerfile](../engines/ace-music-v1-flash/Dockerfile) on [ComfyUI r28](../engines/comfyui/Dockerfile) |
| Flash-Next Hibana r4 | [Hibana NVFP4 abliterated Dockerfile](../engines/hibana-abliterated/Dockerfile) on [Hibana NVFP4 r2](../engines/hibana/Dockerfile) |

## Ports

| port | bind | what |
|---|---|---|
| 22 | all | sshd |
| **8080** | all | **karspark-core**, the only user-facing port |
| 10001–10999 | 127.0.0.1 | engine containers, a fixed port per recipe (see Recipes) |

## Box baseline (after wipe, 2026-10-22)

DGX OS 7.6.0 (Ubuntu 24.04 base), NVIDIA driver 580.178.04, CUDA 13.0, Docker + NVIDIA runtime, Tailscale.
LAN IP `192.168.29.130` (DHCP, Wi-Fi). Kept in `~`: `.ssh`, default dotfiles, `.local/share/keyrings`.

**Host audit, 2026-12-10.** MSI EdgeXpert MS-C931, kernel `7.0.0-1019-nvidia`, BIOS
`5.36_1.8.0`. The 2200 MHz GPU cap was enabled and successful. The model disk shared the root
filesystem on `nvme0n1` with 128 KiB read-ahead. The audited boot default was `graphical.target`.
The owner selected headless boot for the next maintenance restart. MSI firmware updates offered by
LVFS were EC 10800 → 11000, SoC 10900 → 11100 and USB-C PD 522 → 525. Owner commands, verification
and the reversible storage trial are in [host maintenance](../host/README.md).

## Historical verification (2026-11-09)

On core r32 and ComfyUI r16, **84 core tests**, **26 CPU graph/spec cases** and **3 sampler continuation regressions** passed.
Fish r13 also passed CPU lifecycle checks covering success/pause/cancel/failure cleanup,
completed-WAV resume, malformed reference audio and the 180-second reference limit. These isolated
checks load no GPU model and mount no Docker socket. Live jobs, the real grace/hold interval,
restart adoption and automatic return are tracked in [content-validation.md](content-validation.md).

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
