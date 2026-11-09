# Registry: what is on the Spark

Endpoint: **http://100.101.249.74:8080**. Core is the only public service; engines remain loopback-only.

## Release state (2026-11-09)

**Live, verified read-only during this implementation:** `karspark/core:0.1.0-r29`, mode `coding`,
Flash-Next running; no switch in progress. The previously uncommitted audio/core work is preserved in
baseline commit `c9cf110`. This section distinguishes live state from candidate configuration.

**Candidate, not deployed:** `karspark/core:0.1.0-r30` and Fish `3.0.0-r11`. Two active modes, shared media
scheduling, five-minute text grace, 30-minute text idle hold, atomic batches and explicit waiting reasons.
`content_memory_validated` is false; normal deploy refuses this candidate. An approved measurement
deployment uses `scripts/deploy.sh --validate-content`. The candidate requires combined GPU/memory validation before
normal use. Config declaration validation does not prove co-resident safety. See [modes.md](modes.md).

| candidate mode | recipes | declared budget | status |
|---|---|---|---|
| content (default) | fish-drama-3:speech + comfyui:comfy | 60 + 50 = 110 GiB | provisional, combined workloads unmeasured |
| text | qwen3.8-flash:vllm-salient | 100 GiB | existing Flash-Next recipe; renamed mode and changed access/grace policy |

The 60/50 GiB budgets and matching container RAM limits are candidate settings. Validate startup, idle,
Fish with LTX resident, LTX with Fish resident, Klein, family replacements, helpers, long inputs and
reference churn. Record whole-box peaks, temperature, load time and safe supported input limits before
marking this release deployed. Container limits alone may not account for every CUDA allocation.

## Active candidate recipes

| recipe | models | port | runtime | status / measurements |
|---|---|---|---|---|
| qwen3.8-flash:vllm-salient | qwen3.8-flash, alias text | 10011 | karspark/vllm-salient:2026-10-14-77154ca6 | existing live engine; 100 GiB budget; historical ~265 s load |
| fish-drama-3:speech | fish-drama-3 | 10054 | karspark/fish-drama-3:3.0.0-r11 | candidate: finish-only chunks, disabled reference cache, durable result/WAV; prior r10 used by live r29 |
| comfyui:comfy | FLUX.2, FLUX 3 Klein, Qwen layers, LTX-2.5, SeedVR2, ESRGAN, IndexTTS-2.5, BiRefNet, DA3, LaMa | 10020 | karspark/comfyui:0.42.4-r15 | existing adapter; candidate 50 GiB cap; one large family at a time |

Prior isolated telemetry (whole-box, sampled every 10 s; **not combined validation**): LTX in Comfy-only
mode 45.8 GiB typical / 48.4 peak across 11 jobs; Fish across 461 jobs 54.8 GiB typical / p99 64.8 /
historical max 87.4; Klein 16.6 typical / 45.5 peak. Fish's 87.4 GiB outlier was on an older runtime.
Sampling can miss short peaks. Historical speech first chunk ~40 s; Fish load ~4 minutes. No equivalent
r11 co-resident measurements exist yet.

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
  temperature 0.7, top-p 1.0, top-k 0, epsilon cutoff 0.001; r11 retains these.

Historical media timings and recipe-specific checkpoints remain in recipe READMEs and lessons.md.
The clock cap was installed on 2026-10-24 after two hard power-offs; it and core's thermal guard remain
required. The legacy gateway was removed on 2026-10-23. Disk image inventory has not been re-audited;
no claim is made that only the current image tags remain on the box.

## Weights on disk

| weights | dir | size | for |
|---|---|---|---|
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

Candidate core r30 comes from `core/Dockerfile`; Fish r11 from `engines/fish-drama-3/Dockerfile` (pinned
upstream source). ComfyUI r15 comes from `engines/comfyui/Dockerfile`; Flash-Next keeps its existing
vllm-salient image. `scripts/build-images.sh` records exact active build tags. Archived audio/voice
images remain historical artifacts and are not built as part of this deployment. Nothing is installed
on the host. See the recipe/engine READMEs for revisions and upstream sources.

## Ports

| port | bind | what |
|---|---|---|
| 22 | all | sshd |
| **8080** | all | **karspark-core** (the gateway until cutover), the only user-facing port |
| 10001–10999 | 127.0.0.1 | engine containers, a fixed port per recipe (see Recipes) |

## Box baseline (after wipe, 2026-10-22)

DGX OS 7.6.0 (Ubuntu 24.04 base), NVIDIA driver 580.178.04, CUDA 13.0, Docker + NVIDIA runtime, Tailscale.
LAN IP `192.168.29.130` (DHCP, Wi-Fi). Kept in `~`: `.ssh`, default dotfiles, `.local/share/keyrings`.

## Candidate verification (2026-11-09)

Local tests: **74 passed**, using fake engines and a fake clock, including HTTP, Streamable HTTP MCP and
Python SDK flows. All **26 CPU ComfyUI graph/spec cases** passed on Spark without GPU weights or a Docker
socket mount. OpenAPI was regenerated; Python compilation, shell syntax and diff whitespace checks pass.
These checks do not execute Fish r11 inference or establish combined content memory/performance.
The normal deployment gate was tested and refused the unvalidated profile before remote changes.
