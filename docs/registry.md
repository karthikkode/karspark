# Registry: what is on the Spark

## English voice cloning evaluation (2026-11-04)

Fish Audio Drama 3: official FP8 checkpoint
`fishaudio/drama-3@78e5ab79e49aa9a25abe8799eff2c4d73a1c3216` is downloaded to
`~/models/audio/fish-drama-3`. All 25 files passed upstream checksum verification.
Native ARM64 runtime `karspark/fish-drama-3:3.0.0-r4` passed the GB10 FP8 kernel smoke test.
The dedicated `fish-speech` mode and `fish-drama-3:speech` recipe are deployed in core r29 with runtime r10 and a 75 GiB budget. Full startup and warm-up took about 4 minutes. The first reference-conditioned speech job succeeded in 40 s and reported 41.3 GiB peak GPU memory. Accent fidelity needs listening review. Runtime r6 is deployed with an FP32 waveform decoder and passed two fresh narration jobs at 46.0 GiB peak GPU allocation. IndexTTS-2.5 is the
existing baseline. See the [model record](../recipes/fish-drama-3/README.md).

## Telugu narration experiment (2026-11-03)

Planned: gemma4-listener:listener / gemma4-12b-listener in dedicated listening mode.
google/gemma-4-12B-it @ 43c9d014b231474fa7212dbb48a762566c2b255d,
~/models/audio/gemma-4-12b-it, 40 GiB recipe budget, port 10050 (loopback only).
Image karspark/audio-listener:1.0.0-r2 inherits ComfyUI r15's tested ARM64 torch runtime
and explicitly installs its pinned audio/HTTP dependencies (r1 lacked these).
Native audio proposals only, not synthesis; Telugu edit quality unverified.

production-media mode loads ComfyUI alone, without the Qwen text planner.
Existing creative and coding modes are unchanged.

Planned source-content check: whisper-audit:audit, public model whisper-telugu-audit,
8 GiB, local Whisper large-v3-turbo at 41f01f3fe87f28c78e2fbf8b568835947dd65ed9.
audio-audit mode retains Gemma listener and adds this engine (48 GiB total).
This ASR is for caption/label auditing, not the primary cleanup decision system.

Planned audio-first take matcher: audio-compare:compare / w2vbert-take-compare,
port 10052, 8 GiB, existing w2v-BERT weights. audio-production mode combines it
with Whisper audit (16 GiB). Gemma free-form timestamp proposals failed the
initial Telugu benchmark; never apply them as cuts. Acoustic similarity is
experimental and requires validation, not a semantic correctness guarantee.

Planned Telugu-specific caption comparison: whisper-te-small:audit, 4 GiB, port
10053, vasista22/whisper-telugu-small @ 717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc,
safe-converted to model.safetensors. audio-production budget becomes 20 GiB.

One endpoint: **`http://100.101.249.74:8080`** (Tailscale). Text (OpenAI `/v1/...`, Anthropic `/v1/messages`),
jobs, files, `/mcp`, `/ui`. Auth: a project key (`Authorization: Bearer <key>`).

**State on 2026-10-23:**
- **Live:** karspark-core `0.1.0-r25` on :8080 with ComfyUI r15 (2.5D tools, deployed 2026-10-25; cutover 2026-10-23; r15 thermal guard 2026-10-24); the gateway is removed. Cold-call voice added 2026-10-28 (core r24, voice r3; r25 made `coldcall` sticky): `coldcall` mode + `caller` key (tier `coldcall`).
  **Built, not deployed:** core r26 (sticky mode waits for live realtime sessions on a non-immediate request; mode
  switches give realtime sessions the stream grace; TTS session counter leak fixed; ASR websocket rate-limited and
  logged) and voice r4 (ASR partials off the event loop, one at a time across sessions, at most every ~0.3 s of audio).
  Box in `coding` (Flash-Next). 55 tests pass. Core sets no `max_tokens` (r10); a looping stream or text job
  is stopped by `loopguard.py`.
- **Creative mode** ran end to end on the GPU: every media tool, pause/resume, cancel, preemption, text-job
  pause, MCP over HTTP. Planner bake-off: **qwen3.8-27b stays** (tool steps 18/18 vs Glimmer 12/18).
- **Resolved issue:** the box hard-powered-off under sustained GPU load (twice: 2026-10-23 16:05, 2026-10-24 01:49 on
  an LTX video run). It's a known GB10 defect (docs/lessons.md); the support case is closed. Fixes: the clock cap
  `host/gb10-clock-cap.service` (**installed** 2026-10-24) and core r15's thermal guard (deployed).

## Service

| what | image | where | status |
|---|---|---|---|
| karspark-core | `karspark/core:0.1.0-r26` | `core/`, unit `core/karspark-core.service`, `--network host`, `:8080` | r25 **deployed** 2026-10-28 (r24: realtime voice routes; r25: sticky coldcall); r26 **built, not deployed** (realtime review fixes) |
| GPU clock cap | host unit `host/gb10-clock-cap.service` (`nvidia-smi -lgc 300,2200`) | `/etc/systemd/system/` | **installed** 2026-10-24 06:13; SM clock 2190 MHz (was 2400) |
| llama-swap gateway (pre-core) | `karspark/gateway:265` | removed from the repo and the box (2026-10-23) | **removed** |

## Modes (`config/modes.yaml`)

| mode | engines | memory | text model | notes |
|---|---|---|---|---|
| `coding` (default) | `qwen3.8-flash:vllm-salient` | 100 GiB | `qwen3.8-flash` | P0, owner keys; holds 30 min after the last coding request |
| `creative` | `qwen3.8-27b:vllm` + `comfyui:comfy` | 113 GiB | `qwen3.8-27b` | planner LLM next to every media model. Switch from coding 262 s; to coding 266 s |
| `coldcall` | `voice:voice` | 12 GiB | — (prospect brain is DeepSeek, external) | realtime calls; `coldcall` tier switches at once. Switch coding→coldcall 29.7 s measured |
| `test` | `qwen3-0.6b:vllm` | 12 GiB | `qwen3-0.6b` | integration tests on the box |

## Recipes

| recipe id | models | port | weights | engine | memory | load time | status |
|---|---|---|---|---|---|---|---|
| `qwen3.8-flash:vllm-salient` | `qwen3.8-flash` | 10011 | `nvidia/Qwen3.8-Flash-Next-NVFP4@fc694b54` | vllm-salient 2026-10-14-77154ca6 | 73.5 GiB weights + 13.6 GiB KV | 265 s cold (core) | **deployed**: 70.6 tok/s 1-stream, 100 tok/s total @8 |
| `qwen3.8-27b:vllm` | `qwen3.8-27b` | 10030 | `unsloth/Qwen3.8-27B-NVFP4@f0b7c9e7` | vllm-salient (confirmed: loads as Qwen3-VL, so it has vision) | 0.31 util ≈ 38 GiB (21.9 GiB weights), 256K ctx | 249 s cold (at 128K) | **deployed** in `creative`; won the bake-off: tool steps 18/18, median 23.8 tok/s |
| `muse-glimmer-30b:vllm-dflash` | `muse-glimmer-30b` | 10031 | `nvidia/Muse-Glimmer-30B-NVFP4@47818374` + drafter `meta-models/Muse-Glimmer-30B-assistant@c676cce9` | vllm-salient (model, parsers and DFlash confirmed in the image) | 0.30 util ≈ 36 GiB (30.5 GiB actual) | 273 s cold | **benched, in no mode**: lost the bake-off on tool steps (12/18). Better prose, 29.1 tok/s median |
| `comfyui:comfy` | `flux2-dev`, `flux3-klein`, `qwen-image-layered`, `ltx-2.5`, `seedvr2-7b`, `seedvr2-7b-sharp`, `seedvr2-3b`, `flux2-refine`, `esrgan-anime`, `esrgan-animevideo`, `indextts-2.5` (speech), `birefnet`, `da3-mono-large`, `lama` | 10020 | below | `karspark/comfyui:0.42.4-r15` | ≤ 75 GiB (one model family at a time) | 10 s | **deployed**: FLUX 1280x720 29 s warm (66 s cold, 98 s with a reference after a swap); layers ×4 at 640 164 s; SeedVR2-7B image ×2 15 s; flux2-refine ×2 ok; LTX t2v 3 s 768x512 56 s (silent); LTX i2v ~5 s 1280x704 97 s avg (60 clips); esrgan-anime video ×3 ~5 s clip 205–224 s (r9); esrgan-animevideo ×3 53–56 s (r11); flux3-klein keyframe with a reference 18 s (r14), edit of a keyframe (remove the characters) 19 s; esrgan-anime image ×2 1280x704 → 2560x1408 ~2 s; remove_background 1.3 s, depth 0.9 s, inpaint (auto mask) 2.7 s at 2560x1408 (r15); SeedVR2-3B video ×2 296 s; pause/resume pixel-identical |
| `qwen3-0.6b:vllm` | `qwen3-0.6b` | 10002 | `Qwen/Qwen3-0.6B@c1899de2` | vLLM 0.32.0 | ~13 GiB (0.08 util) | ~112 s cold | deployed 2026-10-22 (test) |
| `voice:voice` | `parakeet-tdt-0.6b-v2`, `kokoro` | 10040 | `nvidia/parakeet-tdt-0.6b-v2@ae9ad070`, `hexgrad/Kokoro-82M@f3ff3571` | `karspark/voice:1.0.0-r4` (NeMo 3.0.0 + Kokoro 0.9.4) | 2.9 GiB used (12 budget) | mode switch 29.7 s incl. load | r4 **built, not deployed** (ASR partials in a threadpool, ~0.3 s cadence); r3 **deployed** 2026-10-28: TTS first byte 0.11–0.15 s, ASR round-trip 0.38 s exact on a TTS clip |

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

## Images

Everything runs in Docker. Nothing is installed on the host except Docker itself. Only the images below are on the
box (cleaned 2026-10-25); delete an image when the recipe or core moves past it.

| image | what | built from |
|---|---|---|
| `karspark/core:0.1.0-r25` | karspark-core (FastAPI, scheduler, MCP) + docker CLI (live) | `core/Dockerfile` |
| `karspark/core:0.1.0-r26` | karspark-core, realtime review fixes: **built, not deployed** | `core/Dockerfile` |
| `karspark/voice:1.0.0-r3` | voice engine (NeMo ASR + Kokoro) (live) | `engines/voice/Dockerfile` |
| `karspark/voice:1.0.0-r4` | voice engine, ASR partials off the event loop: **built, not deployed** | `engines/voice/Dockerfile` |
| `karspark/comfyui:0.42.4-r15` | ComfyUI + torch 2.13 cu130 + karspark job adapter + pausable sampler nodes + LaMa node + IndexTTS-2.5 worker (own venv, transformers 4.52) | `engines/comfyui/Dockerfile` |
| `karspark/vllm-salient:2026-10-14-77154ca6` | vLLM nightly + 14 Flash-Next patches | `engines/vllm-salient/upstream/Dockerfile` |
| `vllm/vllm-openai@sha256:6ff5ff0d…` (v0.32.0) | stock vLLM, for the `qwen3-0.6b` test recipe only; not kept on the box, pulled when that recipe runs | Docker Hub, pinned digest |
| `karspark/hf-cli:2.2.0-xet1.7.0` | model downloads | `engines/hf-cli/Dockerfile` |
| `karspark/bench:4` | benchmark harness + planner bake-off | `bench/Dockerfile` |

## Ports

| port | bind | what |
|---|---|---|
| 22 | all | sshd |
| **8080** | all | **karspark-core** (the gateway until cutover), the only user-facing port |
| 10001–10999 | 127.0.0.1 | engine containers, a fixed port per recipe (see Recipes) |

## Box baseline (after wipe, 2026-10-22)

DGX OS 7.6.0 (Ubuntu 24.04 base), NVIDIA driver 580.178.04, CUDA 13.0, Docker + NVIDIA runtime, Tailscale.
LAN IP `192.168.29.130` (DHCP, Wi-Fi). Kept in `~`: `.ssh`, default dotfiles, `.local/share/keyrings`.

Whisper audit engine r2: supports legacy Telugu fine-tune generation metadata, derived from its own tokenizer. Used for authorized transcript-based retake editing as well as caption audits.

2026-11-03 audio update: whisper-te-small-audit supports transcript-based retake editing and optional audio_word_timestamps. Experimental word timing requires acoustic validation. Core r27 startup retains the saved full mode when a stale engine remains, rather than adopting a healthy subset as a different mode.

Whisper engine r4 handles Transformers 5 timestamp-generation dictionaries as well as the standard token tensor result.
