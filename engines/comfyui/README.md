# Engine: comfyui

The validation image `karspark/comfyui:0.42.4-r34` is built by `scripts/build-images.sh`. The
[base Dockerfile](Dockerfile) produces r28. The [Flash Dockerfile](../ace-music-v1-flash/Dockerfile)
adds the Flash worker, [IndicF5 worker](../indicf5/README.md) and refreshed adapter to that image.

- `python:3.12-slim` (pinned digest) + torch **2.13.0+cu130**, torchvision 0.28.0, torchaudio 2.11.0,
  comfy-kitchen 0.2.39 (built 2026-10-22, 6.9 GB; full set in `/opt/pip-freeze.txt` inside the image)
- ComfyUI **v0.42.4** (`3f438ca6`), fetched on the laptop as a commit tarball (GitHub crawls from the Spark)
  and checked to be that commit
- `extra_model_paths.yaml`: maps ComfyUI's model folders to `~/models` (read-only)
- `adapter/`: our process in front of ComfyUI, called only by karspark-core. One job = one ComfyUI run in a
  shared job folder (`/jobs/<id>/{in,out,ckpt}`): `POST /v1/run`, `GET /v1/jobs/{id}`, `/pause`, `/cancel`,
  `POST /v1/free`. Everything else (UI, `/prompt`, `/ws`) is proxied so core's `/comfyui/` serves the real
  app. The graphs are in `adapter/workflows.py`, flattened from the official templates in the image
  (`comfyui_workflow_templates_json/templates/`)
- `karspark_nodes/`: `KarsparkSampler`, a pausable `SamplerCustomAdvanced` that every graph uses. It writes
  `progress.json` each step; when `PAUSE` exists it saves the latent and step to `ckpt/` and stops. Running the
  same job again skips finished stages (`*.done.pt`) and continues the interrupted one from its saved step
  (ancestral noise is fast-forwarded, so the result matches an uninterrupted run)
- r31 adds the [ACE Music v1 Flash worker](../../recipes/ace-music-v1-flash/README.md) in
  `/ace/venv`. It uses stock Transformers BF16 with the [pinned upstream package](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/73ec27d10620fcfb670c9ff6bc588b6a22bfd76e).
  The model reads the read-only `/models/audio/ace-music-v1-flash` mount and leaves the staged
  DSpark drafter unused. A paused job restarts from the saved seed.
- r28 adds an offline, per-job ACE-Step music worker. [Weights and job parameters](../../recipes/acestep-v15-xl-base/README.md)
- r27 protects the hue of skin and clothing when a plate is lit by cool daylight.
- r26 adds automatic foreground exposure and colour matching and a centred background zoom to studio video. It uses the existing matting weights.
- r25 adds the on-demand [Robust Video Matting worker](../../recipes/rvm-mobilenetv3/README.md). It estimates one alpha value per pixel using recurrent state from the preceding video frames. The adapter runs the worker inside the ComfyUI container.
- r16: Euler checkpoints save after the completed latent update. Thermal resumes always advance a step,
  avoiding repeated re-evaluation of the same hot step. CPU checks compare repeated pause/resume
  against uninterrupted Euler and seeded ancestral output, including rectified-flow sampling.
- r15: the 2.5D helpers. `KarsparkInpaint` (LaMa through spandrel, which ComfyUI already bundles) and model
  folders for ComfyUI's native BiRefNet `RemoveBackground` and Depth Anything 3 nodes (`background_removal`,
  `geometry_estimation`, `inpaint` in `extra_model_paths.yaml`). No new Python packages.
- r14: image model `flux3-klein` (FLUX 3 Image Klein NVFP4, `qwen3vl_4b` int8 text encoder, the FLUX.2 VAE), from
  BFL's `flux3_klein_int8_mi2i` workflow without its prompt upsampler. r12 and r13 were test builds (an LTX NVFP4
  option, a temporal x2 option, SageAttention); all three measured no better (docs/lessons.md) and are gone.
- r11: `KarsparkUpscaleWithModel` takes `rescale` and resizes each frame on the GPU (antialiased bicubic). The
  GAN upscale paths use it instead of `ImageScaleBy` lanczos, which ran per frame on the CPU: `esrgan-animevideo` ×3
  of a ~5 s 720p clip 124 s → 54 s, SSIM 0.99 against the lanczos output.
- r10: `esrgan-animevideo` (realesr-animevideov3) for `upscale_image` / `upscale_video`; scale 4 skips the lanczos pass.
- r9: `KarsparkUpscaleWithModel` (fp16, whole frames, channels-last) replaces ComfyUI's fp32 512-px-tile upscaler
  for `esrgan-anime` and `flux2-refine`: 1.8x faster end to end, same output (mean diff 0.0004, no tile seams).
- r8: `upscale_video` takes `esrgan-anime` (RealESRGAN per frame, then lanczos; the anime path to 4K).
  Checkpoints are fsynced before the rename, and an unreadable one (a power cut) is set aside and its stage redone.
- `tts/`: the IndexTTS-2.5 speech worker (r7). Upstream `index-tts` at `d9e41aac` (laptop-fetched tarball)
  in `/opt/indextts`, its runtime in `/opt/tts/venv` (`--system-site-packages`: it reuses the image's torch,
  but has its own transformers 4.52.1, which IndexTTS pins and ComfyUI's 5.x can't replace). Two upstream
  pieces are swapped in `worker.py`, not patched in the source: the text normaliser uses `wetext` (pynini, which
  WeTextProcessing needs, has no aarch64 wheel) and `torchaudio.load` uses soundfile (torchaudio 2.11 loads
  through TorchCodec, which isn't installed). The adapter starts the worker on the first speech job and stops
  it on `/v1/free`, so its memory is released like any model-family swap
- `tools/validate_graphs.py`: ComfyUI's own validator over every graph, on CPU with no weights loaded.
  Run it with `scripts/validate-comfy-graphs.sh`, which is safe while another model owns the GPU
- `asr/worker.py`: on-demand Indic-Transcribe Core at pinned source revision `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`.
  A dedicated venv adds soundfile 0.14.0. Source/tokenizer licences are copied into `/opt/asr/upstream`;
  weights stay under `/models/audio/indic-transcribe-core`. It retains upstream float32 audio preprocessing
  and silence cuts, checks EOS, preserves raw repetitions, and fsyncs completed source chunks. `/v1/free`
  stops and awaits both ASR and TTS workers before acknowledging; it refuses active work.
  `scripts/validate-transcription.sh` checks lifecycle, exact resampling and chunk-boundary parity on CPU.
  See [transcription.md](../../docs/transcription.md) for the public contract and validation limits.

- `speaker/worker.py` (r21): per-job SpeechBrain ECAPA-TDNN speaker similarity (`speechbrain/spkrec-ecapa-voxceleb`
  at `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`). Its venv `/opt/spk/venv` adds speechbrain 1.1.2 (+ hyperpyyaml,
  ruamel.yaml, joblib, soundfile) over the image's torch. Only model classes are imported; weights are the converted
  `embedding_model.safetensors`, strictly loaded. The adapter starts the worker for one job and awaits its exit
  before publishing the job's state. `scripts/validate-speaker.sh` checks SpeechBrain parity, decoding and lifecycle on CPU.

**Changing `adapter/` or `extra_model_paths.yaml` means a new image:** bump the `-rN` suffix in
`scripts/build-images.sh` and `recipes/comfyui/comfy.yaml`, since the build skips tags that already exist.

GB10 flags (see docs/lessons.md): `--disable-pinned-memory --reserve-vram 4`. Never `--highvram`/`--gpu-only`.
Inputs, outputs and checkpoints live in the job folder that core mounts at `/jobs`; core owns their lifetime.

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
