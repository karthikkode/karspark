# Registry: what is on the Spark

Endpoint: **http://100.101.249.74:8080**. Core is the only public service; engines remain loopback-only.

## Release state (2026-11-09)

Core **r37**, Fish **r14** and ComfyUI **r20** implement the content-first service with English/Telugu ASR. The active modes
are `content` (default) and owner-authorised `text`. The co-resident memory gate is enabled from the
corrected live measurements below. The real 30-minute text hold, deployment adoption and automatic
return passed: core began returning at 17:06:23.636 IST and content was ready at 17:12:40.389 IST.
Queued Klein and fresh Fish work succeeded; final health showed an empty queue, no blocked engines
and zero container restarts. See [content-validation.md](content-validation.md) for results, incidents
and tested limits.

| mode | recipes | declared budget |
|---|---|---|
| content (default) | fish-drama-3:speech + comfyui:comfy | 60 + 50 = 110 GiB |
| text | qwen3.8-flash:vllm-salient | 100 GiB |

These are admission budgets with matching media container RAM limits, not measured CUDA ceilings.
Every media workload shares one GPU reservation. Core frees the idle ComfyUI family before fresh Fish
inference and waits for 60 GiB available whole-box memory; Fish releases transient allocations between
chunks. A failed eviction or uncertain backend stop blocks further media execution.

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

## Active recipes

| recipe | models | port | runtime | measurements / behavior |
|---|---|---|---|---|
| qwen3.8-flash:vllm-salient | qwen3.8-flash, alias text | 10011 | karspark/vllm-salient:2026-10-14-77154ca6 | 100 GiB budget; historical ~265 s load; owner/coding access |
| fish-drama-3:speech | fish-drama-3 | 10054 | karspark/fish-drama-3:3.0.0-r14 | finish-only chunks, disabled reference cache, durable WAV/results, scratch cleanup; 1–700 text characters and reference ≤180 s, or no reference with an optional `voice_description` (r14) |
| comfyui:comfy | FLUX.2, FLUX 3 Klein, Qwen layers, LTX-2.5, SeedVR2, ESRGAN, IndexTTS-2.5, BiRefNet, DA3, LaMa, Indic-Transcribe Core | 10020 | karspark/comfyui:0.42.4-r20 | 50 GiB budget; one family; on-demand ASR/TTS workers stop on eviction |

Corrected r32/r13 co-resident measurements: LTX 1280×704, 5 s/24 fps with sound effects took 125.95 s
with 98.12 GiB whole-box peak; Fish with a 176.03-second FP32 reference and 700 characters took 103.35 s
with 92.60 GiB peak. Long-reference and reference-churn cases completed on their first attempt without
engine/core restart or OOM. Pause/resume, cancellation and grace-period content execution also passed.
Exact jobs, versions and transition evidence are recorded in the validation report.
Measurements sample whole-box `MemAvailable` and hottest ACPI thermal zone every second; brief peaks
can be missed. Older isolated-engine measurements remain historical and are not co-resident guarantees.

## Retained inactive recipes and history

Qwen-27B, Muse Glimmer, Qwen-0.6B, realtime voice, Gemma listener, Whisper large-v3-turbo, Whisper Telugu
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

## Weights on disk

| weights | dir | size | for |
|---|---|---|---|
| `bodhan-ai/indic-transcribe-core@e083ab7d` | `~/models/audio/indic-transcribe-core` | 4.89 GB selected files | `comfyui:comfy` transcription worker |
| `nvidia/Qwen3.8-Flash-Next-NVFP4@fc694b54` | `~/models/llm/qwen3.8-flash-next-nvfp4` | 132.7 GB | `qwen3.8-flash:vllm-salient` |
| `Qwen/Qwen3-0.6B@c1899de2` | `~/models/llm/qwen3-0.6b` | 1.5 GB | `qwen3-0.6b:vllm` |
| `unsloth/Qwen3.8-27B-NVFP4@f0b7c9e7` | `~/models/llm/qwen3.8-27b-nvfp4` | 23.4 GB | `qwen3.8-27b:vllm` (downloaded 2026-10-23) |
| `nvidia/Muse-Glimmer-30B-NVFP4@47818374` + `meta-models/Muse-Glimmer-30B-assistant@c676cce9` | `~/models/llm/muse-glimmer-30b-{nvfp4,assistant}` | 24 + 4.8 GB | `muse-glimmer-30b:vllm-dflash` (downloaded 2026-10-23) |
| `black-forest-labs/FLUX.2-dev-NVFP4@142b87e7` (pure NVFP4) | `~/models/image/flux2-dev-nvfp4` | 21.0 GB | `flux2-dev` |
| `Comfy-Org/flux2-dev@ed33133c` (Mistral FP4 TE, Turbo LoRA v2, VAE) | `~/models/image/flux2-dev-comfy` | 15.4 GB | `flux2-dev`, `flux2-refine` |
| `Lightricks/LTX-2.5@49b093a3` (distilled int8-convrot, Gemma-4 12B int8 TE, VAEs, 2× upscaler) | `~/models/video/ltx-2.5` | 39.7 GB | `ltx-2.5` |
| `black-forest-labs/flux-3-image-klein-comfy@feef60b0` (NVFP4 diffusion model, `qwen3vl_4b` int8 TE, workflows; gated, licence accepted by the owner) | `~/models/image/flux3-klein-comfy` | 10.2 GB | `flux3-klein` |
| `Comfy-Org/Qwen-Image-Layered_ComfyUI@02130716` (fp8mixed transformer, layered VAE) | `~/models/image/qwen-image-layered-comfy` | 20.8 GB | `qwen-image-layered` |
| `Comfy-Org/Qwen-Image_ComfyUI@1f12b17b` (Qwen2.5-VL 7B fp8_scaled TE only) | `~/models/image/qwen-image-te` | 9.4 GB | `qwen-image-layered` |
| `Comfy-Org/SeedVR2@df488797` (7B fp16, 7B sharp int8, 3B fp16, VAE) | `~/models/image/seedvr2` | 32.1 GB | `seedvr2-*` |
| `IndexTeam/IndexTTS-2.5@c39ce5ba` (no emotion-text model) | `~/models/audio/indextts-2.5` | 4.3 GB | `indextts-2.5` |
| `facebook/w2v-bert-2.0@da985ba0` (safetensors only) | `~/models/audio/w2v-bert-2.0` | 2.3 GB | `indextts-2.5` |
| `funasr/campplus@e4b6ede7` (campplus_cn_common.bin) | `~/models/audio/campplus` | 28 MB | `indextts-2.5` |
| `nvidia/bigvgan_v2_22khz_80band_256x@633ff708` (generator only) | `~/models/audio/bigvgan-v2-22khz` | 449 MB | `indextts-2.5` |
| voice `narrator-male` = `IndexTeam/IndexTTS-2-Demo` space `examples/voice_05.wav` @ `b01840e8`, mono, −7 dB | `~/models/audio/indextts-voices` | 1.5 MB | `indextts-2.5` |
| RealESRGAN x4plus anime 6B (GitHub v0.2.2.4 → safetensors, `scripts/fetch-pth.sh`) | `~/models/image/upscale-gan` | 18 MB | `esrgan-anime`, `flux2-refine` |
| realesr-animevideov3 (GitHub v0.2.5.0, sha256 b8a83768…, → safetensors) | `~/models/image/upscale-gan` | 2.4 MB | `esrgan-animevideo` |
| `Comfy-Org/BiRefNet@25511f87` (`birefnet.safetensors`, MIT) | `~/models/vision/birefnet` | 444 MB | `birefnet` |
| `Comfy-Org/Depth-Anything-3@1aaeea51` (`depth_anything_3_mono_large.safetensors`, Apache-2.0) | `~/models/vision/depth-anything-3` | 1.34 GB | `da3-mono-large` |
| `fashn-ai/LaMa@da55aaf9` (`big-lama.pt` → safetensors by `scripts/convert-weights.sh`, Apache-2.0) | `~/models/image/lama` | 204 MB | `lama` |

## Images and build sources

Core r37 comes from `core/Dockerfile`; Fish r14 from `engines/fish-drama-3/Dockerfile` (pinned
upstream source; its Triton comes from the retained ComfyUI r17 image). ComfyUI r20 comes from `engines/comfyui/Dockerfile`; Flash-Next keeps its existing
vllm-salient image. `scripts/build-images.sh` records exact active build tags. Archived audio/voice
images remain historical artifacts and are not built as part of this deployment. Nothing is installed
on the host. See the recipe/engine READMEs for revisions and upstream sources.

## Ports

| port | bind | what |
|---|---|---|
| 22 | all | sshd |
| **8080** | all | **karspark-core**, the only user-facing port |
| 10001–10999 | 127.0.0.1 | engine containers, a fixed port per recipe (see Recipes) |

## Box baseline (after wipe, 2026-10-22)

DGX OS 7.6.0 (Ubuntu 24.04 base), NVIDIA driver 580.178.04, CUDA 13.0, Docker + NVIDIA runtime, Tailscale.
LAN IP `192.168.29.130` (DHCP, Wi-Fi). Kept in `~`: `.ssh`, default dotfiles, `.local/share/keyrings`.

## Verification (2026-11-09)

**84 core tests**, **26 CPU graph/spec cases**, and **3 sampler continuation regressions** pass.
The Fish image also passes CPU lifecycle checks covering success/pause/cancel/failure cleanup,
completed-WAV resume, malformed reference audio and the 180-second reference limit. These isolated
checks load no GPU model and mount no Docker socket. Live jobs, the real grace/hold interval,
restart adoption and automatic return are tracked in [content-validation.md](content-validation.md).
