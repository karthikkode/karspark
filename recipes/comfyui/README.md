# comfyui (images, layers, video, speech, music, transcription, speaker similarity)

**Candidate for 2026-12-16** — Core r51 runs ComfyUI r32 beside Fish r21 in `content`.
The [registry](../../docs/registry.md) records the deployed validation candidate.
The [mixed-workload memory check](../../docs/content-validation.md#pending-content-validation)
remains open and `content_memory_validated` is false. Use `scripts/deploy.sh --check` for a
read-only comparison and follow the [deployment standard](../../docs/standard.md).

One container, `karspark/comfyui:0.42.4-r32` ([engine](../../engines/comfyui/README.md)), serves every
diffusion model. Weights are read-only from `~/models` via `extra_model_paths.yaml`. The graphs live in
[workflows.py](../../engines/comfyui/adapter/workflows.py). Each one is the official ComfyUI template
for that model, flattened, and checked with `scripts/validate-comfy-graphs.sh`.

ComfyUI r32 adds the owner-only [IndicF5 training and audition worker](../indicf5/README.md).
Only the separate, private adapter output directory has a writable model mount.
The [first training workload](../../docs/content-validation.md#indicf5-training-on-2026-12-16) took
23 min 18 s. Whole-box memory samples reached 69.7 GiB with Fish resident.

ComfyUI r31 adds [ACE Music v1 Flash](../ace-music-v1-flash/README.md) alongside
[ACE-Step XL Base](../acestep-v15-xl-base/README.md). Both run offline as per-job workers inside
the same recipe. The `music` capability uses the shared media slot and 50 GiB budget.

ComfyUI r27 adds foreground lighting and colour matching and a centred background zoom to the
[studio worker](../rvm-mobilenetv3/README.md). The original r25 worker completed a live 48-frame,
512 × 512 GPU composite in 3.50 s with Fish resident.

r24 added Hindi ASR to the on-demand English/Telugu worker introduced in r17. The adapter
retains r16's completed-step thermal checkpoints. See [transcription.md](../../docs/transcription.md)
for the validation limits. ComfyUI r21 added a per-job ECAPA-TDNN speaker-similarity worker.
It uses the existing media budget and keeps no model family resident. See
[speaker-similarity.md](../../docs/speaker-similarity.md) and [its recipe README](../ecapa-voxceleb/README.md).

Core serializes media preparation and inference and frees idle ComfyUI weights before Fish allocation.
The [December 5 handoff check](../../docs/content-validation.md#2026-12-05-fish-r21-co-resident-release)
ran 1344×768 Klein, ESRGAN ×2 and 1280×704 LTX i2v with four Fish lanes resident.
The 97.33 GiB whole-box peak and 83.8 °C temperature were measured on core r39, **ComfyUI r21**
and Fish r21. ComfyUI has retained its 50 GiB budget since that run.

## Models

| model (`"model"`) | what | weights | revision |
|---|---|---|---|
| `indicf5-lora` | Owner-only adapter training and paired auditions | `ai4bharat/IndicF5` → `~/models/audio/indicf5` | `fb652a96e508091045890dae5bb99fe511facbcf` |
| `indic-transcribe-core` | English, Telugu/mixed or Hindi/mixed recorded audio to raw native-script text/JSON; on-demand worker, not a graph | `bodhan-ai/indic-transcribe-core` → `~/models/audio/indic-transcribe-core` | `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537` |
| `ecapa-voxceleb` | speaker similarity: cosine of ECAPA-TDNN speaker embeddings, reference vs. each take, whole take and ~3 s windows; per-job worker, not a graph | `speechbrain/spkrec-ecapa-voxceleb` → `~/models/audio/ecapa-voxceleb` | `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` |
| `flux2-dev` | FLUX.2 [dev] NVFP4 (pure). Default: Turbo LoRA v2 at 12 steps. Up to 6 reference images for character consistency | `black-forest-labs/FLUX.2-dev-NVFP4` → `~/models/image/flux2-dev-nvfp4`; Mistral-3 FP4 TE, Turbo LoRA, VAE from `Comfy-Org/flux2-dev` → `~/models/image/flux2-dev-comfy` | `142b87e7`, `ed33133c` |
| `flux3-klein` | FLUX 3 Image Klein, 5.6B distilled, NVFP4, 16 steps, CFG 1. Up to 6 reference images (`ReferenceMultiLatent`). ~3.5x faster than `flux2-dev` with the same character identity; line art a little softer. It copies a reference into every shot, so pass the sheet only to shots that show the character. Prompts with "painterly", "watercolor" or "texture" come out blotchy and grainy; ask for "smooth flat cel colours, crisp line art, no grain" | `black-forest-labs/flux-3-image-klein-comfy` → `~/models/image/flux3-klein-comfy` (NVFP4 diffusion model, `qwen3vl_4b` int8 TE); VAE from `flux2-dev` | `feef60b0` |
| `qwen-image-layered` | splits an image into RGBA layers (input for the parallax pipeline). fp8mixed | `Comfy-Org/Qwen-Image-Layered_ComfyUI` → `~/models/image/qwen-image-layered-comfy`; Qwen2.5-VL 7B fp8 TE from `Comfy-Org/Qwen-Image_ComfyUI` → `~/models/image/qwen-image-te` | `02130716`, `1f12b17b` |
| `ltx-2.5` | LTX-2.5 22B distilled (int8-convrot), text-to-video, image-to-video, first + last frame. Silent by default | `Lightricks/LTX-2.5` → `~/models/video/ltx-2.5` (Gemma-4 12B int8 TE, video/audio VAE, 2× latent upscaler) | `49b093a3` |
| `seedvr2-7b`, `seedvr2-7b-sharp`, `seedvr2-3b` | SeedVR2 one-step upscaler for images and video (7B fp16 = best quality, 7B sharp int8 = more detail, 3B fp16 = faster, video default) | `Comfy-Org/SeedVR2` → `~/models/image/seedvr2` | `df488797` |
| `esrgan-animevideo` | realesr-animevideov3, Real-ESRGAN's compact model for anime video: ~10x faster than `esrgan-anime`, a little softer | official GitHub release v0.2.5.0 (sha256 `b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d`), `scripts/fetch-pth.sh` → `~/models/image/upscale-gan` |
| `esrgan-anime` (also the first step of `flux2-refine`) | RealESRGAN x4plus anime 6B. Instant, adds no detail | official GitHub release v0.2.2.4, converted to safetensors by `scripts/fetch-pth.sh` → `~/models/image/upscale-gan` | sha256 `f872d837…` (.pth) |
| `ace-music-v1-flash` (`music`) | Instrumental cues with a 10–60 second target and optional inline ABC score. [Weights and parameters](../ace-music-v1-flash/README.md) | `ACE-Music/ACE-Music-V1-Flash` → `~/models/audio/ace-music-v1-flash` | `24af681c6be59f85cca8213a898de2e0b854ea04` |
| `acestep-v15-xl-base` (`music`) | Instrumental cues of 10–30 seconds at 48 kHz stereo. [Trial and parameters](../acestep-v15-xl-base/README.md) | `ACE-Music/acestep-v15-xl-base-diffusers` → `~/models/audio/acestep-v15-xl-base` | `8f40447d` |
| `rvm-mobilenetv3` (`studio_video`) | Recurrent human matting and studio compositing for recorded camera video. See the [worker recipe](../rvm-mobilenetv3/README.md). | `SJTU-TES/RobustVideoMatting` → `~/models/vision/rvm-mobilenetv3` | `3c88b194` |
| `birefnet` (`remove_background`, and `inpaint` with `auto_mask`) | BiRefNet (general), ComfyUI's native `RemoveBackground`: a soft foreground matte at 1024 px. ToonOut (BiRefNet tuned on anime) was tried and dropped: it kept chunks of wall with the character | `Comfy-Org/BiRefNet` → `~/models/vision/birefnet` (MIT) | `25511f87` |
| `da3-mono-large` (`depth`) | Depth Anything 3 mono-large, ComfyUI's native DA3 nodes: relative depth (near = white) and a sky mask | `Comfy-Org/Depth-Anything-3` → `~/models/vision/depth-anything-3` (Apache-2.0) | `1aaeea51` |
| `lama` (`inpaint`) | LaMa big-lama through spandrel (`KarsparkInpaint`). Fills small and medium holes well; a large hole comes out as a soft smear | `fashn-ai/LaMa` `big-lama.pt` (TorchScript of the official Apache-2.0 weights) → `scripts/convert-weights.sh` → `~/models/image/lama/big-lama.safetensors` | `da55aaf9` |
| character LoRAs | for `flux2-dev` | `~/models/image/loras/<name>.safetensors` | ours |
| `indextts-2.5` | IndexTTS-2.5 zero-shot TTS (bf16): text → narration WAV in a cloned voice. Not a ComfyUI graph: the adapter runs it in a worker process with its own venv, and `/v1/free` stops it like any family swap | `IndexTeam/IndexTTS-2.5` → `~/models/audio/indextts-2.5` (no `qwen0.6bemo4-merge`: emotion-from-text is off); `facebook/w2v-bert-2.0` → `~/models/audio/w2v-bert-2.0`; `funasr/campplus` → `~/models/audio/campplus`; `nvidia/bigvgan_v2_22khz_80band_256x` (generator only) → `~/models/audio/bigvgan-v2-22khz` | `c39ce5ba`, `da985ba0`, `e4b6ede7`, `633ff708` |
| voice `narrator-male` | the built-in narrator: `examples/voice_05.wav` of the `IndexTeam/IndexTTS-2-Demo` space (a calm male storyteller, Chinese speaker, 8.4 s; original sha256 `eefb7f4a…`), made mono and turned down 7 dB (`ffmpeg -ac 1 -af volume=-7dB`): the original peaks at 0 dBFS and IndexTTS copies its loudness, which clipped (274 full-scale samples in 10 s, now 17) | `~/models/audio/indextts-voices/narrator-male.wav` (sha256 `e6ec91e4…`) | space `b01840e8` |

## Job parameters (served by karspark-core from phase 2: `/v1/jobs`, MCP)

**Instrumental music** (`music`) defaults to `acestep-v15-xl-base` (10–30 seconds).
Select `model="ace-music-v1-flash"` for a 10–60 second target or to include an inline `abc_score`.
Both need a prompt, default to 25 seconds and take optional `bpm`, `keyscale` and `seed`.
Use the actual duration of Flash's 48 kHz stereo PCM24 WAV for editing. Flash restarts from its
seed on resume. ACE-Step resumes from the saved diffusion step. See the [API](../../docs/api.md#instrumental-music-music).

**Images** (`image`, `layers`): PNG files.

```jsonc
// FLUX.2: text-to-image
{"model": "flux2-dev", "prompt": "...", "size": "832x1216", "n": 1, "seed": 7}
// FLUX.2: character consistency / edit from references (character sheet first). Without "size", the output
// takes the first reference's aspect ratio at 1 MP.
{"model": "flux2-dev", "prompt": "the girl from image 1, wearing the jacket from image 2, in a rainy alley",
 "reference_images": ["<base64 png>", "<base64 png>"],
 "loras": [{"name": "mychar.safetensors", "strength": 0.9}]}
// optional: "turbo": false (base model, 20 steps), "steps", "guidance" (4.0)

// Qwen-Image-Layered: image -> layers (returns one RGBA PNG per layer, background first)
{"model": "qwen-image-layered", "image": "<base64 png>", "layers": 4}
// optional: "prompt" (describe the whole image incl. hidden parts), "resolution": 640 | 1024, "steps" (20), "cfg" (2.5)
```

**Video**: an MP4, **silent by default**. We add music and voices separately.

```jsonc
{"prompt": "she turns toward the camera and smiles, wind in her hair", "first_frame": "<image>",
 "size": "1280x720", "duration": 5, "fps": 24, "seed": 7}
// no frames = text-to-video; first_frame = image-to-video; first_frame + last_frame = first-and-last-frame.
// "audio": "sfx" keeps LTX's soundtrack, steered to sound effects only (no music, no voices).
// size must be a multiple of 64, duration 1..20 s.
```

**Upscaling** (`upscale_image`): render small, then upscale.

```jsonc
{"model": "seedvr2-7b", "image": "<base64 png>", "scale": 2}            // best general quality (default model)
{"model": "flux2-refine", "image": "<base64 png>", "scale": 2,          // anime-safe: keeps FLUX.2's lines/faces
 "prompt": "describe the image", "loras": [{"name": "mychar.safetensors"}], "denoise": 0.35}
{"model": "esrgan-anime", "image": "<base64 png>", "scale": 4}          // instant preview
// scale > 1 and <= 4. seedvr2 also takes "color_correction": lab (default) | wavelet | adain | none
```

**2.5D helpers** (`remove_background`, `depth`, `inpaint`): PNGs at the input size. Small models that stay
loaded next to the diffusion models, so they never cost a family swap.

```jsonc
{"type": "remove_background", "image": "<file_id>"}                  // -> mask_*.png (white = subject), cutout_*.png (RGBA)
{"type": "depth", "image": "<file_id>", "resolution": 1008}          // -> depth_*.png (near = white), sky_*.png
{"type": "inpaint", "image": "<file_id>", "auto_mask": "foreground"} // -> inpaint_*.png: the subject removed
{"type": "inpaint", "image": "<file_id>", "mask": "<file_id>", "grow": 16}   // mask: white = fill
```

**Speech** (`speech`): IndexTTS narration returns a 22.05 kHz mono WAV by default. Fish runs in a separate speech recipe. Video is silent by default or carries SFX when requested; mux narration separately.

```jsonc
{"text": "Paragraph one.\n\nParagraph two.", "voice": "narrator-male", "lang": "EN", "pause_ms": 600, "seed": 7}
// or "voice": "<file_id of a 3-15 s clean speech clip>" to clone it. Spell out numbers you want read aloud.
// The text is split into chunks of whole sentences; a pause keeps finished chunks and resume continues.
```

**Talking video** (`talking_video`): an MP4 whose face follows a speech file, carrying that audio. LTX-2.5's
image+audio-to-video path (template `video_ltx2_3_ia2v`): no new weights, the same 22B model, audio VAE and
upscaler as `video`.

```jsonc
{"image": "<keyframe>", "audio": "<speech wav>", "prompt": "...", "speaker": "the bearded man", "size": "576x1024"}
{"image": "<start>", "last_frame": "<end>", "audio": "<wav>", "prompt": "..."}       // one stage, guides at 0 and -1
{"video": "<clip.mp4>", "audio": "<wav>", "prompt": "..."}   // re-render between the clip's first and end-of-audio frames
// length = the audio after audio_start (or duration), rounded up to 8k+1 frames, <= 20 s
```

`upscale_video`: an MP4 that keeps the source's frame rate (and audio track, if any).

```jsonc
{"model": "seedvr2-3b", "video": "<base64 mp4>", "scale": 2}            // seedvr2-7b for hero shots
{"model": "esrgan-anime", "video": "<base64 mp4>", "scale": 3}          // anime to 4K: 1280x704 -> 3840x2112
```



## Settings and why

The [Layout to Render trial](../../docs/plans/layout-to-render.md) documents the optional LTX-2.5
control adapter, pinned upstream source, and the work needed to validate it with this recipe.

- **FLUX.2**: guidance 4, euler, `Flux2Scheduler`. References are scaled to 1 MP and chained as
  `ReferenceLatent`, exactly as in the template. Turbo LoRA at 12 steps is the default (8 worked, 12 is the owner's pick for quality).
  The base model at 20 steps is about 1.7x slower.
- **Qwen-Image-Layered**: template settings (20 steps, CFG 2.5, 640 px). The model card's original
  50 steps / CFG 4 more than doubles the time. 4 layers by default. Frame 0, the composite, is dropped.
- **LTX-2.5**: the template's distilled two-stage run. 8 steps at half resolution, a 2× latent upscale,
  then 3 steps at full resolution, CFG 1, euler_ancestral. The first frame is anchored at 0.7, then 1.0.
  First + last frame follows `video_ltx2_5_flf2v.json`: one stage at full size, `LTXVAddGuide` at frames 0
  and -1 (0.7, `"frame_strength"`), euler ancestral with eta 0, `LTXVCropGuides`.
- **Audio**: LTX-2.5 always samples audio with the video (the model is joint), but by default we don't
  decode it and the MP4 has no audio track. `"audio": "sfx"` decodes it and appends a direction to the
  prompt: diegetic sound effects only, no music, speech or singing. At CFG 1 a negative prompt has no
  effect, so the direction has to go in the prompt.
  The optional prompt enhancer (gemma4 e2b) is not downloaded, so prompts go in as written; write them
  like the template examples (camera, motion, sound).

- **Talking video**: the uploaded audio is cut from `audio_start` and padded with silence to exactly the
  clip (the adapter probes it with PyAV and writes `in/talk_audio.wav`), encoded by `LTXVAudioVAEEncode`
  and given a zero `SetLatentNoiseMask`, so the sampler keeps it and generates only the video, exactly as
  the template does. Plain `euler` in both stages (the template's choice; ancestral noise fights the fixed
  soundtrack). The MP4 muxes the cut WAV, not a decoded round trip. A re-sync takes the clip's frame 0
  and its frame at the end of the audio and runs the first + last frame graph with the frozen audio, at
  the clip's size and fps. Re-noising the clip's own frames (0.6, 0.9, 1.0, with and without a lower-face
  mask) kept the old mouth motion every time, so that path was removed. LTX does not bind the audio to one
  face: the prompt (and `speaker`) names who talks; two-shots need 704x1280.

- **Upscalers**: SeedVR2 settings come from the official templates (one euler step at denoise 1, tiled
  VAE), except colour correction is `lab` rather than `none`, to keep colours true to the source. SeedVR2
  learned mostly from real footage and can add texture to flat anime shading, so try it on our anime
  before trusting it there. `flux2-refine` is the safe path for character art: RealESRGAN-anime to the
  target size, then FLUX.2 Turbo at denoise 0.35 (about 4 of 12 steps). Video: LTX-2.5 already renders
  at half size and upscales 2× itself, so SeedVR2 is for going past 720p. `esrgan-anime` on video (r8) runs
  RealESRGAN per frame and then a GPU resize to the scale (r11): no diffusion and no new texture, the anime path to 4K. It holds
  every 4x frame at once (~170 MB each at 1280x704), so clips over ~8 s at 720p risk running out of memory.

Runs in mode `content` with Fish (110 GiB declared together). ComfyUI loads weights on demand, and core
frees the previous family before a different one runs: historical family sizes were about 34 GB for
FLUX.2, 30 GB for Qwen-Image-Layered and 40 GB for LTX-2.5. Historical whole-box measurements and their
limits are in [content-validation.md](../../docs/content-validation.md). The corrected core r32/Fish r13/
ComfyUI r16 run rendered LTX 1280×704, 5 s/24 fps with sound effects in 125.95 active seconds at
98.12 GiB whole-box peak (85.0 °C hottest ACPI zone). A separate ComfyUI pause/resume case
completed in 47.35 active seconds at 96.42 GiB peak. These are tested inputs, not bounds for API maxima.

## Measured (2026-10-24, a 5 min narrated anime film: 60 shots, 304 s)

| job | time |
|---|---|
| FLUX.2 keyframe, 1280x704, 12 steps, character sheet as reference | 63–65 s each (95 s for the first after a swap) |
| LTX-2.5 image-to-video, ~5 s at 1280x704, silent | 83–132 s, 97 s average; the same average with the 2200 MHz clock cap |
| IndexTTS-2.5 narration | 254 s for 292 s of audio (0.87x real time), worker load ~53 s |
| `esrgan-anime` video ×3 to 3840x2112, ~5 s clip | 339 s on r8 (stock fp32 tiles), 205–224 s on r9 |
| `flux3-klein` keyframe, 1280x704, sheet as reference | 18 s each (23 s first; 221 s after an LTX swap under `--highvram`, which we don't use) |
| `esrgan-animevideo` video ×3, same clips | 120–131 s on r10 (CPU lanczos), 53–56 s on r11 (GPU resize) |
| `flux3-klein` edit with the keyframe as reference ("everyone removed" background), 2026-10-25 | 19 s each (78 in 24.8 min) |
| `esrgan-anime` image ×2, 1280x704 → 2560x1408, 2026-10-25 | ~2 s each (156 in 5.5 min) |
| `remove_background` (BiRefNet), 2560x1408, r15 | 1.2–1.3 s warm, 1.8 s cold |
| `depth` (DA3 mono-large, resolution 1008), 2560x1408, r15 | 0.84–1.1 s warm, 1.4 s cold |
| `inpaint` (LaMa, auto_mask foreground, includes the matte), 2560x1408, r15 | 2.6–2.8 s (3.1 s cold) |
| 36 of those mixed, submitted at once | 60 s (1.66 s a job); `flux3-klein` stayed loaded (next keyframe 9 s) |

The GPU ran at 82–90 C with the hottest ACPI zone at 90–97 C during back-to-back LTX clips. That run ended in a
hard power-off (docs/lessons.md).

When core frees a family before Fish work, the ComfyUI process stays resident. Later image or video
jobs reload their family. See the [November 9 memory incident](../../docs/content-validation.md#incidents-found-and-corrected)
for the workload that led to this check.

## Discrete speech pilots

Core r52 and ComfyUI r33 also support owner-only [Indic-Speak and Svara training](../speech-adapters/README.md).
The sole additional writable mount is the private speech adapter store. The 50 GiB budget applies to
one media family at a time. Neither checkpoint becomes a general speech voice.

ComfyUI r34 also supports owner-only `indic-speak-lora` auditions with paired Vocos and SNAC outputs. See [sampler profiles](../../recipes/speech-adapters/README.md#indic-speak-sampler-comparison).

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
