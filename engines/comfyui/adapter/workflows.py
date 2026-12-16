"""API-format ComfyUI graphs for every karspark media job.

Each graph follows the official ComfyUI template for its model (comfyui-workflow-templates 0.11.94 in this
image), flattened (no subgraphs, switches or math nodes; Python does that) and pointed at our files:

  flux2-dev           image_flux2_fp8.json                 text-to-image, or 1..6 reference images
  flux3-klein         BFL flux3_klein_int8_mi2i.json       the same, 5.6B distilled (16 steps), NVFP4
  qwen-image-layered  image_qwen_image_layered.json        image -> RGBA layers (or text -> layers)
  ltx-2.5             video_ltx2_5_{t2v,i2v,flf2v}.json    text / first frame / first + last frame -> video
  ltx-2.5 (talking)   video_ltx2_3_ia2v.json               image + speech -> video whose face follows the audio
                                                           (the audio latent is frozen); also re-syncs a clip
  seedvr2-*           utility_seedvr2_*_upscale_*.json     one-step upscaling, images and video
  flux2-refine, esrgan-anime                               anime-safe and instant image upscaling
  birefnet            utility_birefnet_remove_background   image -> foreground mask + RGBA cut-out
  da3-mono-large      utility_depth_anything3_image_...    image -> depth map (near = white) + sky mask
  lama                not a template (KarsparkInpaint)     image + mask -> the masked area filled
  indextts-2.5        speech worker in ../tts/worker.py
  ace-music-v1-flash   offline instrumental worker in ../../ace-music-v1-flash/worker.py
  acestep-v15-xl-base  offline instrumental worker in ../music/worker.py

Every sampler is KarsparkSampler (../karspark_nodes), so any job can pause at a step boundary and resume
from its checkpoint. Templates that use KSampler are rebuilt from the same pieces (CFGGuider,
BasicScheduler, KSamplerSelect, RandomNoise) for that reason; the maths is identical.

build(kind, params, inputs, ctx):
  params  the job's parameters, including "seed"
  inputs  logical name -> file name in ComfyUI's input folder: "image", "reference_images" (list),
          "first_frame", "last_frame", "video", "mask", "audio"
  ctx     {"job_dir": "/jobs/<id>", "run_id": "<per attempt>", "out": "<id>/out"} (output folder = /jobs)
          talking_video also gets "talk": talking_plan() of the probed audio/video (the adapter fills it in)

Check graphs offline with scripts/validate-comfy-graphs.sh (ComfyUI's own validator, no GPU).
"""
import re


FLUX2 = {
    "unet": "flux2-dev-nvfp4.safetensors",
    "clip": "mistral_3_small_flux2_fp4_mixed.safetensors",
    "vae": "flux2-vae.safetensors",
    "turbo_lora": "Flux2TurboComfyv2.safetensors",
}
FLUX3_KLEIN = {
    "unet": "flux3-image-klein-nvfp4.safetensors",
    "clip": "qwen3vl_4b_int8_convrot.safetensors",
    "vae": "flux2-vae.safetensors",                 # klein uses the FLUX.2 VAE
}
QWEN_LAYERED = {
    "unet": "qwen_image_layered_fp8mixed.safetensors",
    "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_layered_vae.safetensors",
}
LTX25 = {
    "unet": "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "clip": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
    "vae": "ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
    "upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}
SEEDVR2 = {
    "seedvr2-7b": "seedvr2_7b_fp16.safetensors",                       # best quality (images)
    "seedvr2-7b-sharp": "seedvr2_7b_sharp_int8_convrot.safetensors",   # more detail; watch faces
    "seedvr2-3b": "seedvr2_3b_fp16.safetensors",                       # faster (video default)
}
SEEDVR2_VAE = "seedvr2_ema_vae_fp16.safetensors"
ESRGAN_ANIME = "RealESRGAN_x4plus_anime_6B.safetensors"
ESRGAN_ANIME_VIDEO = "realesr-animevideov3.safetensors"   # Real-ESRGAN compact, built for anime video
GAN_FILES = {"esrgan-anime": ESRGAN_ANIME, "esrgan-animevideo": ESRGAN_ANIME_VIDEO}
# Small vision models for 2.5D work (cut-outs, parallax, clean backgrounds). ~0.2-1.3 GB each; they stay loaded
# next to the diffusion models (core's family() treats them as negligible).
# BiRefNet general (MIT). ToonOut (BiRefNet tuned on anime) was tried: it kept chunks of wall with the character.
BG_REMOVAL = {"birefnet": "birefnet.safetensors"}
DEPTH = {"da3-mono-large": "depth_anything_3_mono_large.safetensors"}   # Depth Anything 3 mono (Apache-2.0)
INPAINT = {"lama": "big-lama.safetensors"}                   # LaMa big-lama (Apache-2.0)

# Distilled schedules, verbatim from the LTX-2.5 templates.
LTX_SIGMAS_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_SIGMAS_STAGE2 = "0.85, 0.7250, 0.4219, 0.0"
# Template default minus "cartoon" (we make anime). With the distilled model's CFG 1 it has little effect.
LTX_NEGATIVE = "pc game, console game, video game, childish, ugly, blurry, distorted"
# LTX-2.5 always generates a soundtrack with the video. We keep videos silent unless asked: "audio": "sfx"
# keeps the track and steers it to sound effects only. CFG is 1, so the negative prompt can't do this;
# the direction goes in the prompt.
LTX_AUDIO_MODES = ("none", "sfx")
LTX_SFX_DIRECTION = ("Audio: only the diegetic sound effects of the scene (footsteps, wind, cloth, impacts, "
                     "ambience). No music, no background score, no speech, no voices, no singing.")

MAX_REFS = 6

# IndexTTS-2.5 (speech), under /models (= ~/models, read-only). The worker links these into the layout the
# upstream code expects. Voices are short reference clips; the narrator is the IndexTTS-2 demo's voice_05.
SPEECH = {
    "model_dir": "/models/audio/indextts-2.5",
    "w2v_bert": "/models/audio/w2v-bert-2.0",
    "campplus": "/models/audio/campplus/campplus_cn_common.bin",
    "bigvgan": "/models/audio/bigvgan-v2-22khz",
}
VOICES_DIR = "/models/audio/indextts-voices"
VOICES = {"narrator-male": "narrator-male.wav"}
SPEECH_LANGS = ("EN", "ZH", "JA", "ES", "FR", "DE", "KO", "YUE")
MAX_SPEECH_CHARS = 20000
TRANSCRIPTION_REVISION = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"
SPEAKER_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"   # speechbrain/spkrec-ecapa-voxceleb
MAX_SPEAKER_TAKES = 500
MAX_VOICE_CLIPS = 5000

# Public model names per job type; the first is the default.
MODELS = {
    "image": ["flux2-dev", "flux3-klein"],
    "layers": ["qwen-image-layered"],
    "video": ["ltx-2.5"],
    "talking_video": ["ltx-2.5"],
    "studio_video": ["rvm-mobilenetv3"],
    "music": ["acestep-v15-xl-base", "ace-music-v1-flash"],
    "upscale_image": ["seedvr2-7b", "seedvr2-7b-sharp", "seedvr2-3b", "flux2-refine", "esrgan-anime", "esrgan-animevideo"],
    "upscale_video": ["seedvr2-3b", "seedvr2-7b", "seedvr2-7b-sharp", "esrgan-anime", "esrgan-animevideo"],
    "speech": ["indextts-2.5"],
    "transcription": ["indic-transcribe-core"],
    "speaker_similarity": ["ecapa-voxceleb"],
    "voice_lora": ["indicf5-lora", "indic-speak-lora", "svara-tts-v1-lora"],
    "remove_background": ["birefnet"],
    "depth": ["da3-mono-large"],
    "inpaint": ["lama"],
}


class WorkflowError(Exception):
    pass


class Graph:
    """Tiny builder: add() returns the node id; out(id, slot) is a link."""

    def __init__(self, ctx):
        self.nodes = {}
        self.ctx = ctx

    def add(self, class_type, **inputs):
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    @staticmethod
    def out(nid, slot=0):
        return [nid, slot]

    def sample(self, noise, guider, sampler, sigmas, latent, stage):
        """Pausable SamplerCustomAdvanced. `sigmas` and `latent` are links, the rest node ids."""
        return self.add("KarsparkSampler", noise=self.out(noise), guider=self.out(guider), sampler=self.out(sampler),
                        sigmas=sigmas, latent_image=latent, job_dir=self.ctx["job_dir"], stage=stage,
                        run_id=self.ctx["run_id"])

    def prefix(self, name):
        return f'{self.ctx["out"]}/{name}'


def build(kind, params, inputs, ctx):
    builders = {"image": build_image, "layers": build_layers, "video": build_video,
                "music": build_music, "talking_video": build_talking_video, "studio_video": build_studio_video,
                "upscale_image": build_upscale_image, "upscale_video": build_upscale_video,
                "speech": build_speech, "remove_background": build_remove_background, "depth": build_depth,
                "inpaint": build_inpaint, "transcription": build_transcription,
                "speaker_similarity": build_speaker_similarity, "voice_lora": build_voice_lora}
    if kind not in builders:
        raise WorkflowError(f"unknown job type {kind!r}")
    model = params.get("model") or MODELS[kind][0]
    if model not in MODELS[kind]:
        raise WorkflowError(f"model {model!r} can't do {kind}; use one of: {', '.join(MODELS[kind])}")
    return builders[kind]({**params, "model": model}, inputs, ctx)


def build_music(params, inputs, ctx):
    flash = params["model"] == "ace-music-v1-flash"
    allowed = {"model", "prompt", "duration", "seed", "bpm", "keyscale"}
    if flash:
        allowed.add("abc_score")
    if params.keys() - allowed or inputs:
        raise WorkflowError("music accepts " + ", ".join(sorted(allowed)) + " with no input files")
    score = params.get("abc_score")
    if score is not None and (not isinstance(score, str) or len(score) > 8000
                              or not re.search(r"(?ms)^K:[^\n]+\n.+?\|", score)):
        raise WorkflowError("abc_score needs a K: header and a complete bar in at most 8000 characters")
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1500:
        raise WorkflowError("music prompt must contain 1 to 1500 characters")
    duration = params.get("duration", 25)
    limit = 60 if flash else 30
    if type(duration) not in (int, float) or not 10 <= duration <= limit:
        raise WorkflowError(f"music duration must be 10 to {limit} seconds")
    seed = params.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise WorkflowError("music seed must be an integer from 0 to 4294967295")
    bpm = params.get("bpm")
    if bpm is not None and (type(bpm) is not int or not 30 <= bpm <= 300):
        raise WorkflowError("music bpm must be an integer from 30 to 300")
    keyscale = params.get("keyscale")
    if keyscale is not None and (not isinstance(keyscale, str)
                                 or not re.fullmatch(r"[A-G][#b]? (major|minor)", keyscale)):
        raise WorkflowError("music keyscale must be a key such as D minor or F# major")
    return {**({"abc_score": score.strip()} if score else {}),
            "model": params["model"], "prompt": prompt.strip(), "duration": float(duration),
            "seed": seed, "bpm": bpm, "keyscale": keyscale, "job_dir": ctx["job_dir"], "out": ctx["out"]}


def build_studio_video(params, inputs, ctx):
    for name in ("video", "background"):
        if not isinstance(inputs.get(name), str) or not inputs[name]:
            raise WorkflowError(f"{name} is required for studio_video")
    unknown = params.keys() - {"model", "grade", "lighting_match", "background_scale"}
    if unknown:
        raise WorkflowError(f"unsupported studio_video parameter: {', '.join(sorted(unknown))}")
    grade = params.get("grade", "neutral")
    if grade not in ("neutral", "warm", "cool"):
        raise WorkflowError("grade must be neutral, warm or cool")
    lighting_match = params.get("lighting_match", "auto")
    if lighting_match not in ("auto", "off"):
        raise WorkflowError("lighting_match must be auto or off")
    scale = params.get("background_scale", 1.0)
    if type(scale) not in (int, float) or not 1 <= scale <= 2:
        raise WorkflowError("background_scale must be a number from 1 to 2")
    return {"model": params["model"], "grade": grade, "lighting_match": lighting_match,
            "background_scale": float(scale), "video": "/jobs/" + inputs["video"],
            "background": "/jobs/" + inputs["background"], "job_dir": ctx["job_dir"],
            "out": ctx["out"], "run_id": ctx["run_id"]}


def build_transcription(params, inputs, ctx):
    if not inputs.get("audio"):
        raise WorkflowError("audio is required for transcription")
    language = params.get("language")
    if language not in ("en", "te", "hi"):
        raise WorkflowError("transcription requires language='en', 'te' (Telugu, including mixed English) "
                            "or 'hi' (Hindi, including mixed English)")
    return {"transcription": True, "model": params["model"], "language": language,
            "model_dir": "/models/audio/indic-transcribe-core", "model_revision": TRANSCRIPTION_REVISION,
            "audio": "/jobs/" + inputs["audio"], "job_dir": ctx["job_dir"], "out": ctx["out"]}


def check_voice_params(params, error=WorkflowError):
    if params.keys() - {"seed", "model"}:
        raise error("voice_lora accepts only model and seed alongside the uploaded manifest and clips")
    if type(params.get("seed")) is not int or not 0 <= params["seed"] < 2**31:
        raise error("voice_lora seed must be an integer from 0 to 2147483647")


def build_voice_lora(params, inputs, ctx):
    check_voice_params(params)
    clips = inputs.get("clips")
    if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_VOICE_CLIPS:
        raise WorkflowError(f"clips must list 1..{MAX_VOICE_CLIPS} audio files")
    if inputs.keys() != {"manifest", "clips"}:
        raise WorkflowError("voice_lora requires manifest and clips")

    def staged(path, stem):
        # Only the files staged by core for this attempt, never a caller-supplied host path.
        prefix = ctx["job_dir"].rsplit("/", 1)[-1] + "/in/" + stem
        if not isinstance(path, str) or not path.startswith(prefix) or not re.fullmatch(
                r"(?:\.[A-Za-z0-9_-]+)?", path[len(prefix):]):
            raise WorkflowError("voice_lora expects job-local input files")
        return ctx["job_dir"] + "/in/" + stem + path[len(prefix):]

    return {"model": params["model"], "seed": params["seed"], "job_dir": ctx["job_dir"],
            "run_id": ctx["run_id"], "out": ctx["out"], "manifest": staged(inputs["manifest"], "manifest"),
            "clips": [staged(x, f"clips_{i}") for i, x in enumerate(clips)]}


def build_speaker_similarity(params, inputs, ctx):
    reference, takes = inputs.get("reference"), inputs.get("takes")
    if not reference or isinstance(reference, list):
        raise WorkflowError("reference (one audio file of the target voice) is required for speaker_similarity")
    if isinstance(takes, str):
        takes = [takes]
    if not takes or not 1 <= len(takes) <= MAX_SPEAKER_TAKES:
        raise WorkflowError(f"takes must list 1..{MAX_SPEAKER_TAKES} audio files")
    labels = params.get("labels")
    if labels is not None and (not isinstance(labels, list) or len(labels) != len(takes) or any(
            not isinstance(x, str) or not 1 <= len(x) <= 200 for x in labels)):
        raise WorkflowError("labels must be a list of 1..200-character strings, one per take")

    def seconds(name, default, low, high):
        v = params.get(name, default)
        if v is None:
            v = default
        if type(v) not in (int, float) or not low <= v <= high:
            raise WorkflowError(f"{name} must be {low:g}..{high:g} seconds")
        return float(v)
    window = seconds("window_s", 3.0, 1.0, 10.0)
    hop = seconds("hop_s", 1.5, 0.25, window)
    return {"speaker_similarity": True, "model": params["model"], "model_revision": SPEAKER_REVISION,
            "model_dir": "/models/audio/ecapa-voxceleb", "reference": "/jobs/" + reference,
            "takes": ["/jobs/" + t for t in takes], "labels": labels, "window_s": window, "hop_s": hop,
            "job_dir": ctx["job_dir"], "out": ctx["out"]}


def _size(params, default, multiple):
    s = params.get("size") or default
    try:
        w, h = (int(x) for x in str(s).lower().split("x"))
    except ValueError:
        raise WorkflowError(f"size must be WIDTHxHEIGHT, got {s!r}")
    if not (256 <= w <= 4096 and 256 <= h <= 4096):
        raise WorkflowError("size must be between 256 and 4096 on each side")
    return w // multiple * multiple, h // multiple * multiple


def _seed(params):
    return int(params.get("seed", 0))


def _loras(g, model, params):
    """Character/style LoRAs from ~/models/image/loras: [{"name": "x.safetensors", "strength": 1.0}]."""
    for lora in params.get("loras") or []:
        if not isinstance(lora, dict) or not lora.get("name"):
            raise WorkflowError('loras must be a list of {"name": ..., "strength": ...}')
        model = g.add("LoraLoaderModelOnly", model=g.out(model), lora_name=lora["name"],
                      strength_model=float(lora.get("strength", 1.0)))
    return model


def _flux2_model(g, params, turbo):
    unet = g.add("UNETLoader", unet_name=FLUX2["unet"], weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name=FLUX2["clip"], type="flux2", device="default")
    vae = g.add("VAELoader", vae_name=FLUX2["vae"])
    m = unet
    if turbo:
        m = g.add("LoraLoaderModelOnly", model=g.out(m), lora_name=FLUX2["turbo_lora"], strength_model=1.0)
    return _loras(g, m, params), clip, vae


# ---------------------------------------------------------------- images
def build_image(params, inputs, ctx):
    """FLUX.2 [dev]. Default: the Turbo LoRA at 12 steps; "turbo": false = the base model at 20 steps.
    Up to 6 reference images (character sheets, style, objects), chained as ReferenceLatent like the
    template. Without "size", a reference-image job takes the first reference's aspect ratio at 1 MP."""
    if not params.get("prompt"):
        raise WorkflowError("prompt is required")
    refs = list(inputs.get("reference_images") or [])
    if len(refs) > MAX_REFS:
        raise WorkflowError(f"at most {MAX_REFS} reference images")
    if params["model"] == "flux3-klein":
        return _flux3_klein(params, refs, ctx)
    turbo = params.get("turbo", True)
    steps = int(params.get("steps") or (12 if turbo else 20))
    g = Graph(ctx)
    m, clip, vae = _flux2_model(g, params, turbo)
    cond = g.add("CLIPTextEncode", text=params["prompt"], clip=g.out(clip))
    cond = g.add("FluxGuidance", conditioning=g.out(cond), guidance=float(params.get("guidance", 4.0)))
    first_size = None
    for name in refs:
        img = g.add("LoadImage", image=name)
        img = g.add("ImageScaleToTotalPixels", image=g.out(img), upscale_method="area", megapixels=1.0,
                    resolution_steps=1)
        if first_size is None:
            first_size = g.add("GetImageSize", image=g.out(img))
        lat = g.add("VAEEncode", pixels=g.out(img), vae=g.out(vae))
        cond = g.add("ReferenceLatent", conditioning=g.out(cond), latent=g.out(lat))
    if first_size is not None and not params.get("size"):
        w, h = g.out(first_size, 0), g.out(first_size, 1)
    else:
        w, h = _size(params, "1024x1024", 16)
    latent = g.add("EmptyFlux2LatentImage", width=w, height=h, batch_size=1)
    out = g.sample(g.add("RandomNoise", noise_seed=_seed(params)),
                   g.add("BasicGuider", model=g.out(m), conditioning=g.out(cond)),
                   g.add("KSamplerSelect", sampler_name="euler"),
                   g.out(g.add("Flux2Scheduler", steps=steps, width=w, height=h)), g.out(latent), "flux2")
    img = g.add("VAEDecode", samples=g.out(out), vae=g.out(vae))
    g.add("SaveImage", images=g.out(img), filename_prefix=g.prefix("image"))
    return g.nodes


def _flux3_klein(params, refs, ctx):
    """FLUX 3 Image Klein (distilled): BFL's mi2i template without its prompt upsampler (callers write full
    prompts). 16 steps, CFG 1, flux shift log(16); references go in through ReferenceMultiLatent. Without
    "size", a reference job takes the first reference's aspect ratio at 1 MP, like flux2-dev."""
    g = Graph(ctx)
    unet = g.add("UNETLoader", unet_name=FLUX3_KLEIN["unet"], weight_dtype="default")
    m = g.add("ModelSamplingFlux", model=g.out(_loras(g, unet, params)), max_shift=2.77259, base_shift=2.77259,
              width=1024, height=1024)
    clip = g.add("CLIPLoader", clip_name=FLUX3_KLEIN["clip"], type="flux3", device="default")
    vae = g.add("VAELoader", vae_name=FLUX3_KLEIN["vae"])
    pos = g.add("CLIPTextEncode", text=params["prompt"], clip=g.out(clip))
    neg = g.add("CLIPTextEncode", text="", clip=g.out(clip))
    first_size = None
    if refs:
        imgs = {}
        for i, name in enumerate(refs):
            img = g.add("LoadImage", image=name)
            if first_size is None:
                small = g.add("ImageScaleToTotalPixels", image=g.out(img), upscale_method="area", megapixels=1.0,
                              resolution_steps=16)
                first_size = g.add("GetImageSize", image=g.out(small))
            imgs[f"images.image{i}"] = g.out(img)
        ref = g.add("ReferenceMultiLatent", positive=g.out(pos), negative=g.out(neg), vae=g.out(vae),
                    resolution="resize", **{"resolution.megapixels": 1.0}, **imgs)
        pos, neg = g.out(ref, 0), g.out(ref, 1)
    else:
        pos, neg = g.out(pos), g.out(neg)
    if first_size is not None and not params.get("size"):
        w, h = g.out(first_size, 0), g.out(first_size, 1)
    else:
        w, h = _size(params, "1024x1024", 16)
    latent = g.add("EmptyFlux2LatentImage", width=w, height=h, batch_size=1)
    # The template's KSampler(euler, simple, CFG 1, 16 steps), in pieces so it can pause.
    out = g.sample(g.add("RandomNoise", noise_seed=_seed(params)),
                   g.add("CFGGuider", model=g.out(m), positive=pos, negative=neg, cfg=1.0),
                   g.add("KSamplerSelect", sampler_name="euler"),
                   g.out(g.add("BasicScheduler", model=g.out(m), scheduler="simple",
                               steps=int(params.get("steps") or 16), denoise=1.0)), g.out(latent), "flux3")
    img = g.add("VAEDecode", samples=g.out(out), vae=g.out(vae))
    g.add("SaveImage", images=g.out(img), filename_prefix=g.prefix("image"))
    return g.nodes


def build_layers(params, inputs, ctx):
    """Qwen-Image-Layered: splits "image" into `layers` RGBA layers (background first) for parallax.
    The optional prompt describes the whole picture, including what is hidden behind foreground objects;
    it does not pick the layers. No image = text-to-layers at "size". Template settings: 20 steps, CFG 2.5,
    640 px (the model card's 50 steps / CFG 4 is ~2.5x slower); "resolution": 1024 for high-res."""
    layers = int(params.get("layers", 4))
    if not 1 <= layers <= 10:
        raise WorkflowError("layers must be 1..10")
    g = Graph(ctx)
    unet = g.add("UNETLoader", unet_name=QWEN_LAYERED["unet"], weight_dtype="default")
    m = g.add("ModelSamplingAuraFlow", model=g.out(unet), shift=1.0)
    clip = g.add("CLIPLoader", clip_name=QWEN_LAYERED["clip"], type="qwen_image", device="default")
    vae = g.add("VAELoader", vae_name=QWEN_LAYERED["vae"])
    pos = g.add("CLIPTextEncode", text=params.get("prompt", ""), clip=g.out(clip))
    neg = g.add("CLIPTextEncode", text=params.get("negative_prompt", ""), clip=g.out(clip))
    if inputs.get("image"):
        img = g.add("LoadImage", image=inputs["image"])
        img = g.add("ImageScaleToMaxDimension", image=g.out(img), upscale_method="lanczos",
                    largest_size=int(params.get("resolution", 640)))
        size = g.add("GetImageSize", image=g.out(img))
        w, h = g.out(size, 0), g.out(size, 1)
        lat = g.add("VAEEncode", pixels=g.out(img), vae=g.out(vae))
        pos = g.add("ReferenceLatent", conditioning=g.out(pos), latent=g.out(lat))
        neg = g.add("ReferenceLatent", conditioning=g.out(neg), latent=g.out(lat))
    else:
        if not params.get("prompt"):
            raise WorkflowError("give an image to split, or a prompt for text-to-layers")
        w, h = _size(params, "640x640", 16)
    latent = g.add("EmptyQwenImageLayeredLatentImage", width=w, height=h, layers=layers, batch_size=1)
    # The template's KSampler(euler, simple, CFG 2.5, 20 steps), in pieces so it can pause.
    out = g.sample(g.add("RandomNoise", noise_seed=_seed(params)),
                   g.add("CFGGuider", model=g.out(m), positive=g.out(pos), negative=g.out(neg),
                         cfg=float(params.get("cfg", 2.5))),
                   g.add("KSamplerSelect", sampler_name="euler"),
                   g.out(g.add("BasicScheduler", model=g.out(m), scheduler="simple",
                               steps=int(params.get("steps", 20)), denoise=1.0)), g.out(latent), "layers")
    # Frame 0 is the composite; keep frames 1.. (the layers) as a batch of RGBA images.
    out = g.add("LatentCut", samples=g.out(out), dim="t", index=1, amount=16384)
    out = g.add("LatentCutToBatch", samples=g.out(out), dim="t", slice_size=1)
    img = g.add("VAEDecode", samples=g.out(out), vae=g.out(vae))
    g.add("SaveImage", images=g.out(img), filename_prefix=g.prefix("layer"))
    return g.nodes


# ---------------------------------------------------------------- video
def build_video(params, inputs, ctx):
    """LTX-2.5 distilled. The inputs pick the template:
      no frames            text-to-video: 8 steps at half size, 2x latent upscale, 3 refine steps
      first_frame          image-to-video: the same two stages, the frame anchored at 0.7, then 1.0
      first + last frame   one stage at full size, guides at frames 0 and -1 (strength 0.7)
    "size" is a multiple of 64 (default 1280x720), "duration" 1..20 s (default 5), "fps" (default 24).
    "audio": "none" (default, silent video) or "sfx" (sound effects only, never music or voices).
    The template's optional prompt enhancer is not installed; prompts go in as written."""
    if not params.get("prompt"):
        raise WorkflowError("prompt is required")
    if inputs.get("last_frame") and not inputs.get("first_frame"):
        raise WorkflowError("last_frame needs first_frame too")
    audio_mode = params.get("audio", "none")
    if audio_mode not in LTX_AUDIO_MODES:
        raise WorkflowError(f"audio must be one of: {', '.join(LTX_AUDIO_MODES)}")
    w, h = _size(params, "1280x720", 64)
    fps = int(params.get("fps", 24))
    duration = float(params.get("duration", 5))
    if not 1 <= duration <= 20:
        raise WorkflowError("duration must be 1..20 seconds")
    frames = int(round(duration * fps / 8)) * 8 + 1  # LTX wants 8k+1 frames
    prompt = params["prompt"] + ("\n\n" + LTX_SFX_DIRECTION if audio_mode == "sfx" else "")
    g = Graph(ctx)
    unet = g.add("UNETLoader", unet_name=LTX25["unet"], weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name=LTX25["clip"], type="ltxv", device="default")
    vae = g.add("VAELoader", vae_name=LTX25["vae"])
    avae = g.add("VAELoader", vae_name=LTX25["audio_vae"])
    pos = g.add("CLIPTextEncode", text=prompt, clip=g.out(clip))
    neg = g.add("CLIPTextEncode", text=params.get("negative_prompt", LTX_NEGATIVE), clip=g.out(clip))
    cond = g.add("LTXVConditioning", positive=g.out(pos), negative=g.out(neg), frame_rate=float(fps))
    # The model is audio+video; the audio latent is sampled either way and simply not decoded for "none".
    audio = g.add("LTXVEmptyLatentAudio", frames_number=frames, frame_rate=fps, batch_size=1, audio_vae=g.out(avae))
    if inputs.get("last_frame"):
        video_lat, audio_lat = _ltx_first_last(g, inputs, unet, vae, cond, audio, w, h, frames, params)
    else:
        video_lat, audio_lat = _ltx_two_stage(g, inputs, unet, vae, cond, audio, w, h, frames, params)
    imgs = g.add("VAEDecodeTiled", samples=video_lat, vae=g.out(vae), tile_size=512, overlap=64,
                 temporal_size=64, temporal_overlap=16)
    extra = {}
    if audio_mode != "none":
        extra["audio"] = g.out(g.add("LTXVAudioVAEDecode", samples=audio_lat, audio_vae=g.out(avae)))
    video = g.add("CreateVideo", images=g.out(imgs), fps=float(fps), bit_depth=8, **extra)
    g.add("SaveVideo", video=g.out(video), filename_prefix=g.prefix("video"), format="auto", **{"format.codec": "auto"})
    return g.nodes


def _ltx_two_stage(g, inputs, unet, vae, cond, audio, w, h, frames, params, sampler="euler_ancestral"):
    """video_ltx2_5_t2v / i2v. Returns (video latent link, audio latent link). The talking graph (ia2v
    template) samples with plain euler: ancestral noise fights the frozen soundtrack."""
    ups = g.add("LatentUpscaleModelLoader", model_name=LTX25["upscaler"])
    guider = g.add("LTXVDualCFGGuider", model=g.out(unet), positive=g.out(cond, 0), negative=g.out(cond, 1),
                   video_cfg=1.0, audio_cfg=1.0)
    sampler = g.add("KSamplerSelect", sampler_name=sampler)
    first = None
    if inputs.get("first_frame"):
        first = g.add("LoadImage", image=inputs["first_frame"])
        first = g.add("ImageScaleToMaxDimension", image=g.out(first), upscale_method="lanczos", largest_size=1536)
        first = g.add("LTXVPreprocess", image=g.out(first), img_compression=18)
    # Stage 1: half resolution.
    v = g.add("EmptyLTXVLatentVideo", width=w // 2, height=h // 2, length=frames, batch_size=1)
    if first:
        v = g.add("LTXVImgToVideoInplace", vae=g.out(vae), image=g.out(first), latent=g.out(v), strength=0.7,
                  bypass=False)
    av = g.add("LTXVConcatAVLatent", video_latent=g.out(v), audio_latent=g.out(audio))
    s1 = g.sample(g.add("RandomNoise", noise_seed=_seed(params)), guider, sampler,
                  g.out(g.add("ManualSigmas", sigmas=LTX_SIGMAS_STAGE1)), g.out(av), "ltx-s1")
    sep = g.add("LTXVSeparateAVLatent", av_latent=g.out(s1))
    # Stage 2: 2x latent upscale, re-anchor the first frame, refine.
    v = g.add("LTXVLatentUpsampler", samples=g.out(sep, 0), upscale_model=g.out(ups), vae=g.out(vae))
    if first:
        v = g.add("LTXVImgToVideoInplace", vae=g.out(vae), image=g.out(first), latent=g.out(v), strength=1.0,
                  bypass=False)
    av = g.add("LTXVConcatAVLatent", video_latent=g.out(v), audio_latent=g.out(sep, 1))
    s2 = g.sample(g.add("RandomNoise", noise_seed=42), guider, sampler,
                  g.out(g.add("ManualSigmas", sigmas=LTX_SIGMAS_STAGE2)), g.out(av), "ltx-s2")
    sep = g.add("LTXVSeparateAVLatent", av_latent=g.out(s2))
    return g.out(sep, 0), g.out(sep, 1)


def _ltx_first_last(g, inputs, unet, vae, cond, audio, w, h, frames, params, sampler=None):
    """video_ltx2_5_flf2v: one stage at full size. Returns (video latent link, audio latent link).
    inputs["first_frame"/"last_frame"] is a file name, or a link to an IMAGE already in the graph."""
    def frame(name):
        img = inputs[name] if isinstance(inputs[name], list) else g.out(g.add("LoadImage", image=inputs[name]))
        img = g.add("ImageScale", image=img, upscale_method="nearest-exact", width=w, height=h, crop="center")
        return g.add("LTXVPreprocess", image=g.out(img), img_compression=18)

    first, last = frame("first_frame"), frame("last_frame")
    v = g.add("EmptyLTXVLatentVideo", width=w, height=h, length=frames, batch_size=1)
    a = g.add("LTXVAddGuide", positive=g.out(cond, 0), negative=g.out(cond, 1), vae=g.out(vae), latent=g.out(v),
              image=g.out(first), frame_idx=0, strength=float(params.get("frame_strength", 0.7)))
    b = g.add("LTXVAddGuide", positive=g.out(a, 0), negative=g.out(a, 1), vae=g.out(vae), latent=g.out(a, 2),
              image=g.out(last), frame_idx=-1, strength=float(params.get("frame_strength", 0.7)))
    guider = g.add("LTXVDualCFGGuider", model=g.out(unet), positive=g.out(b, 0), negative=g.out(b, 1),
                   video_cfg=1.0, audio_cfg=1.0)
    av = g.add("LTXVConcatAVLatent", video_latent=g.out(b, 2), audio_latent=g.out(audio))
    s = g.sample(g.add("RandomNoise", noise_seed=_seed(params)), guider,
                 g.add("KSamplerSelect", sampler_name=sampler) if sampler else
                 g.add("SamplerEulerAncestral", eta=0.0, s_noise=1.0),
                 g.out(g.add("ManualSigmas", sigmas=LTX_SIGMAS_STAGE1)), g.out(av), "ltx-flf")
    sep = g.add("LTXVSeparateAVLatent", av_latent=g.out(s))
    crop = g.add("LTXVCropGuides", positive=g.out(b, 0), negative=g.out(b, 1), latent=g.out(sep, 0))
    return g.out(crop, 2), g.out(sep, 1)


# ---------------------------------------------------------------- talking video (audio-driven)
TALK_MAX_S = 20.0
TALK_DEFAULT_SIZE = "576x1024"      # 9:16; the size the Us & Mischief shorts render at


def talking_plan(params, media=None):
    """Frame count and timing for a talking_video job, from the probed media:
      media = {"audio_s": seconds of the uploaded audio, "video_frames": n, "video_fps": f (re-sync only)}
    Without media (submit-time validation in core) it assumes a 5 s clip. Returns
      {"fps", "frames" (8k+1), "seconds" (= (frames-1)/fps, the length the audio is cut or padded to),
       "audio_start", "resync" (bool)}."""
    media = media or {}
    resync = bool(params.get("_resync"))
    try:
        audio_start = float(params.get("audio_start", 0))
    except (TypeError, ValueError):
        raise WorkflowError("audio_start must be a number of seconds")
    if audio_start < 0:
        raise WorkflowError("audio_start must be >= 0")
    if resync and media.get("video_fps"):
        fps = float(media["video_fps"])
    else:
        fps = float(params.get("fps", 24))
    if not 8 <= fps <= 60:
        raise WorkflowError("fps must be 8..60")
    if params.get("duration") is not None:
        try:
            seconds = float(params["duration"])
        except (TypeError, ValueError):
            raise WorkflowError("duration must be a number of seconds")
    elif media.get("audio_s") is not None:
        seconds = float(media["audio_s"]) - audio_start
    else:
        seconds = 5.0
    if seconds <= 0.2:
        raise WorkflowError("the audio after audio_start is too short (needs more than 0.2 s)")
    if seconds > TALK_MAX_S:
        raise WorkflowError(f"talking_video is at most {TALK_MAX_S:.0f} s; split the line or set duration")
    frames = -(-int(round(seconds * fps * 1000)) // 8000) * 8 + 1    # round up to 8k+1, covering the audio
    if resync and media.get("video_frames"):
        have = int(media["video_frames"])
        if have < 9:
            raise WorkflowError("the video is too short to re-sync (needs at least 9 frames)")
        frames = min(frames, (have - 1) // 8 * 8 + 1)               # never past the end of the clip
    return {"fps": fps, "frames": frames, "seconds": (frames - 1) / fps, "audio_start": audio_start,
            "resync": resync}


def build_talking_video(params, inputs, ctx):
    """LTX-2.5 image + speech -> a clip whose mouth, jaw, face and small head moves follow the audio
    (laughs, gasps and sighs too). The official image-audio-to-video template (video_ltx2_3_ia2v): the audio
    is encoded by LTX's audio VAE and given a zero noise mask, so the joint audio/video model only generates
    the picture, conditioned on that soundtrack. The output MP4 carries the uploaded audio itself (cut or
    padded with silence to the clip), not a VAE round trip.

      image (+ last_frame)  keyframe-driven: the i2v two-stage graph (half size, 2x upscale, refine), or one
                            stage at full size with guides at frames 0 and -1 when last_frame is given
      video                 re-sync an existing clip: the shot is re-rendered between the clip's own first frame
                            and its frame at the end of the audio (the first + last frame graph), so framing,
                            start and end match and the motion in between follows the audio. (Re-noising
                            the clip's own frames, at 0.6, 0.9 or 1.0, with or without a lower-face mask, kept
                            the old mouth motion and never re-synced, so there is no strength/mask option.)
    params: prompt (required; say who speaks and how, e.g. laughing), speaker (optional: who speaks, added
    to the prompt as a direction), size (multiple of 64, default 576x1024; a re-sync defaults to the clip's
    size), fps (24), audio_start (s), duration (s, default = the audio after audio_start, max 20), seed,
    frame_strength (first+last frame guides, 0.7)."""
    if not params.get("prompt"):
        raise WorkflowError("prompt is required (describe the shot and who is speaking)")
    if not inputs.get("audio"):
        raise WorkflowError("audio is required (the speech or sound the face should follow)")
    if inputs.get("video") and (inputs.get("image") or inputs.get("last_frame")):
        raise WorkflowError("give either video (re-sync a clip) or image (+ last_frame), not both")
    if not inputs.get("video") and not inputs.get("image"):
        raise WorkflowError("image (the keyframe) or video (a clip to re-sync) is required")
    if inputs.get("mask") or params.get("mask") or params.get("strength") is not None:
        raise WorkflowError("talking_video takes no mask or strength: re-noising a clip keeps its old mouth motion, "
                            "so a video is re-rendered between its first and last frames instead")
    resync = bool(inputs.get("video"))
    plan = ctx.get("talk") or talking_plan({**params, "_resync": resync})
    fps, frames = plan["fps"], plan["frames"]
    speaker = params.get("speaker")
    if speaker is not None and (not isinstance(speaker, str) or not speaker.strip() or len(speaker) > 200):
        raise WorkflowError("speaker must be 1..200 characters, e.g. 'the bearded man on the right'")
    prompt = str(params["prompt"]).strip()
    if speaker:
        prompt += (f"\n\nOnly {speaker.strip()} speaks, lips and jaw moving in time with the voice; "
                   "anyone else in the shot listens with their mouth closed.")
    if resync and not params.get("size") and ctx.get("talk_size"):
        w, h = ctx["talk_size"]          # the clip's own size, rounded down to a multiple of 64
    else:
        w, h = _size(params, TALK_DEFAULT_SIZE, 64)
    g = Graph(ctx)
    unet = g.add("UNETLoader", unet_name=LTX25["unet"], weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name=LTX25["clip"], type="ltxv", device="default")
    vae = g.add("VAELoader", vae_name=LTX25["vae"])
    avae = g.add("VAELoader", vae_name=LTX25["audio_vae"])
    pos = g.add("CLIPTextEncode", text=prompt, clip=g.out(clip))
    neg = g.add("CLIPTextEncode", text=params.get("negative_prompt", LTX_NEGATIVE), clip=g.out(clip))
    cond = g.add("LTXVConditioning", positive=g.out(pos), negative=g.out(neg), frame_rate=float(fps))
    # The speech: cut to the clip (the adapter has already padded it with silence), encoded and frozen.
    speech = g.add("TrimAudioDuration", audio=g.out(g.add("LoadAudio", audio=inputs["audio"])),
                   start_index=float(plan["audio_start"]), duration=float(plan["seconds"]))
    alat = g.add("LTXVAudioVAEEncode", audio=g.out(speech), audio_vae=g.out(avae))
    frozen = g.add("SetLatentNoiseMask", samples=g.out(alat),
                   mask=g.out(g.add("SolidMask", value=0.0, width=w, height=h)))
    if resync:
        clip_frames = g.add("GetVideoComponents", video=g.out(g.add("LoadVideo", file=inputs["video"])))
        ends = {"first_frame": g.out(g.add("ImageFromBatch", image=g.out(clip_frames, 0), batch_index=0, length=1)),
                "last_frame": g.out(g.add("ImageFromBatch", image=g.out(clip_frames, 0), batch_index=frames - 1,
                                          length=1))}
        video_lat, _ = _ltx_first_last(g, ends, unet, vae, cond, frozen, w, h, frames, params, sampler="euler")
    elif inputs.get("last_frame"):
        video_lat, _ = _ltx_first_last(g, {"first_frame": inputs["image"], "last_frame": inputs["last_frame"]},
                                       unet, vae, cond, frozen, w, h, frames, params, sampler="euler")
    else:
        video_lat, _ = _ltx_two_stage(g, {"first_frame": inputs["image"]}, unet, vae, cond, frozen, w, h, frames,
                                      params, sampler="euler")
    imgs = g.add("VAEDecodeTiled", samples=video_lat, vae=g.out(vae), tile_size=512, overlap=64,
                 temporal_size=64, temporal_overlap=16)
    video = g.add("CreateVideo", images=g.out(imgs), fps=float(fps), bit_depth=8, audio=g.out(speech))
    g.add("SaveVideo", video=g.out(video), filename_prefix=g.prefix("talk"), format="auto", **{"format.codec": "auto"})
    return g.nodes


# ---------------------------------------------------------------- upscaling
def _scale(params, default):
    s = float(params.get("scale", default))
    if not 1 < s <= 4:
        raise WorkflowError("scale must be > 1 and <= 4")
    return s


def _seedvr2(g, images, model, scale, params, video):
    """SeedVR2 one-step restoration, as in the official templates: lanczos resize to the target, encode,
    one euler step at denoise 1, decode, then colour-match to the resized input. Video goes through
    SeedVR2TemporalChunk, so each chunk is sampled (and checkpointed) on its own."""
    unet = g.add("UNETLoader", unet_name=SEEDVR2[model], weight_dtype="default")
    vae = g.add("VAELoader", vae_name=SEEDVR2_VAE)
    resized = g.add("ImageScaleBy", image=images, upscale_method="lanczos", scale_by=scale)
    pre = g.add("SeedVR2Preprocess", resized_images=g.out(resized))
    temporal = 64 if video else 4096
    lat = g.out(g.add("VAEEncodeTiled", pixels=g.out(pre), vae=g.out(vae), tile_size=512, overlap=128,
                      temporal_size=temporal, temporal_overlap=8))
    if video:
        chunk = g.add("SeedVR2TemporalChunk", latent=lat, temporal_overlap=0, chunking_mode="auto")
        lat = g.out(chunk, 0)
    cond = g.add("SeedVR2Conditioning", model=g.out(unet), vae_conditioning=lat)
    # The template's KSampler(1 step, CFG 1, euler, simple), in pieces so it can pause.
    out = g.out(g.sample(g.add("RandomNoise", noise_seed=_seed(params)),
                         g.add("CFGGuider", model=g.out(unet), positive=g.out(cond, 0), negative=g.out(cond, 1), cfg=1.0),
                         g.add("KSamplerSelect", sampler_name="euler"),
                         g.out(g.add("BasicScheduler", model=g.out(unet), scheduler="simple", steps=1, denoise=1.0)),
                         lat, "seedvr2"))
    if video:
        out = g.out(g.add("SeedVR2TemporalMerge", latents=out, temporal_overlap=g.out(chunk, 1)))
    img = g.add("VAEDecodeTiled", samples=out, vae=g.out(vae), tile_size=512, overlap=128,
                temporal_size=temporal, temporal_overlap=8)
    # The templates use "none"; "lab" (the node default) keeps colours closer to the input.
    return g.add("SeedVR2PostProcessing", images=g.out(img), original_resized_images=g.out(resized),
                 color_correction_method=params.get("color_correction", "lab"))


def build_upscale_image(params, inputs, ctx):
    """Upscale one image ("scale" > 1 and <= 4, default 2):
      seedvr2-7b / seedvr2-7b-sharp / seedvr2-3b   one-step diffusion restoration (best general quality)
      flux2-refine   anime-safe: RealESRGAN-anime to the target size, then FLUX.2 Turbo img2img at low denoise
                     (default 0.35), so lines, shading and the character stay FLUX.2's own. Optional
                     "prompt" (describe the image) and "loras" (the character LoRA)
      esrgan-anime   RealESRGAN x4plus anime 6B, then resized to "scale". Instant, no new detail
      esrgan-animevideo   realesr-animevideov3 (compact, ~10x faster, a little softer)"""
    model = params["model"]
    if not inputs.get("image"):
        raise WorkflowError("image is required")
    scale = _scale(params, 2)
    g = Graph(ctx)
    src = g.add("LoadImage", image=inputs["image"])
    if model in SEEDVR2:
        img = _seedvr2(g, g.out(src), model, scale, params, video=False)
    else:
        gan = g.add("UpscaleModelLoader", model_name=GAN_FILES.get(model, ESRGAN_ANIME))
        img = g.add("KarsparkUpscaleWithModel", upscale_model=g.out(gan), image=g.out(src), rescale=min(1.0, scale / 4))
        if model == "flux2-refine":
            img = _flux2_refine(g, img, params)
    g.add("SaveImage", images=g.out(img), filename_prefix=g.prefix("upscale"))
    return g.nodes


def _flux2_refine(g, img, params):
    denoise = float(params.get("denoise", 0.35))
    if not 0.05 <= denoise <= 0.8:
        raise WorkflowError("denoise must be 0.05..0.8")
    m, clip, vae = _flux2_model(g, params, turbo=True)
    cond = g.add("CLIPTextEncode", text=params.get("prompt", ""), clip=g.out(clip))
    cond = g.add("FluxGuidance", conditioning=g.out(cond), guidance=float(params.get("guidance", 4.0)))
    size = g.add("GetImageSize", image=g.out(img))
    lat = g.add("VAEEncode", pixels=g.out(img), vae=g.out(vae))
    sigmas = g.add("Flux2Scheduler", steps=int(params.get("steps", 12)), width=g.out(size, 0), height=g.out(size, 1))
    sigmas = g.add("SplitSigmasDenoise", sigmas=g.out(sigmas), denoise=denoise)
    # SplitSigmasDenoise's second output is the low-noise tail: img2img from the encoded image.
    out = g.sample(g.add("RandomNoise", noise_seed=_seed(params)),
                   g.add("BasicGuider", model=g.out(m), conditioning=g.out(cond)),
                   g.add("KSamplerSelect", sampler_name="euler"), g.out(sigmas, 1), g.out(lat), "refine")
    return g.add("VAEDecode", samples=g.out(out), vae=g.out(vae))


def build_upscale_video(params, inputs, ctx):
    """Upscale a video, keeping its audio track (if any) and frame rate. "scale" defaults to 2.
      seedvr2-3b (default) / seedvr2-7b / seedvr2-7b-sharp   SeedVR2 restoration; adds texture (real footage)
      esrgan-anime   RealESRGAN x4plus anime 6B per frame, then a GPU resize to "scale". Clean lines, no new detail,
                     fast: the anime path to 4K (720p x3). The 4x frames are held at once (~170 MB a frame at
                     1280x704), so keep clips under ~8 s at 720p.
      esrgan-animevideo   the same with realesr-animevideov3 (Real-ESRGAN compact, made for anime video): ~10x
                     faster, a little softer. scale 4 takes 960x544 to 3840x2176."""
    if not inputs.get("video"):
        raise WorkflowError("video is required")
    scale = _scale(params, 2)
    g = Graph(ctx)
    parts = g.add("GetVideoComponents", video=g.out(g.add("LoadVideo", file=inputs["video"])))
    if params["model"] in GAN_FILES:
        gan = g.add("UpscaleModelLoader", model_name=GAN_FILES[params["model"]])
        img = g.add("KarsparkUpscaleWithModel", upscale_model=g.out(gan), image=g.out(parts, 0), rescale=min(1.0, scale / 4))
    else:
        img = _seedvr2(g, g.out(parts, 0), params["model"], scale, params, video=True)
    v = g.add("CreateVideo", images=g.out(img), fps=g.out(parts, 2), audio=g.out(parts, 1), bit_depth=8)
    g.add("SaveVideo", video=g.out(v), filename_prefix=g.prefix("upscale"), format="auto", **{"format.codec": "auto"})
    return g.nodes


# ---------------------------------------------------------------- speech
def build_speech(params, inputs, ctx):
    """Text -> narration (WAV) via the IndexTTS worker.

    params: text (required), voice (a built-in name, default narrator-male; or upload one as the "voice"
            input, 3-15 s of clean speech), lang (EN default), seed, pause_ms (silence between paragraphs)."""
    text = str(params.get("text") or params.get("prompt") or "").strip()
    if not text:
        raise WorkflowError("text is required")
    if len(text) > MAX_SPEECH_CHARS:
        raise WorkflowError(f"text is longer than {MAX_SPEECH_CHARS} characters; split it into several jobs")
    lang = str(params.get("lang") or "EN").upper()
    if lang not in SPEECH_LANGS:
        raise WorkflowError(f"lang must be one of: {', '.join(SPEECH_LANGS)}")
    if inputs.get("voice"):
        voice = f"/jobs/{inputs['voice']}"
    else:
        name = params.get("voice") or "narrator-male"
        if name not in VOICES:
            raise WorkflowError(f"voice must be one of: {', '.join(VOICES)} (or upload a clip as the voice input)")
        voice = f"{VOICES_DIR}/{VOICES[name]}"
    pause_ms = int(params.get("pause_ms", 600))
    if not 0 <= pause_ms <= 5000:
        raise WorkflowError("pause_ms must be 0..5000")
    return {"speech": True, "text": text, "voice": voice, "lang": lang, "seed": _seed(params),
            "pause_ms": pause_ms, "job_dir": ctx["job_dir"], "out": ctx["out"], "paths": SPEECH}


# ---------------------------------------------------------------- 2.5D helpers: cut-out, depth, fill
def _int(params, name, default, lo, hi):
    try:
        v = int(params.get(name, default))
    except (TypeError, ValueError):
        raise WorkflowError(f"{name} must be an integer")
    if not lo <= v <= hi:
        raise WorkflowError(f"{name} must be {lo}..{hi}")
    return v


def _bg_mask(g, src, model):
    bg = g.add("LoadBackgroundRemovalModel", bg_removal_name=BG_REMOVAL[model])
    return g.add("RemoveBackground", bg_removal_model=g.out(bg), image=g.out(src))


def build_remove_background(params, inputs, ctx):
    """BiRefNet foreground matte at 1024 px, resized to the input. Two outputs: "mask" (greyscale, white =
    foreground) and "cutout" (the input as RGBA, background transparent)."""
    if not inputs.get("image"):
        raise WorkflowError("image is required")
    g = Graph(ctx)
    src = g.add("LoadImage", image=inputs["image"])
    mask = _bg_mask(g, src, params["model"])
    g.add("SaveImage", images=g.out(g.add("MaskToImage", mask=g.out(mask))), filename_prefix=g.prefix("mask"))
    # JoinImageWithAlpha takes ComfyUI's inverted mask convention (1 = transparent)
    rgba = g.add("JoinImageWithAlpha", image=g.out(src), alpha=g.out(g.add("InvertMask", mask=g.out(mask))))
    g.add("SaveImage", images=g.out(rgba), filename_prefix=g.prefix("cutout"))
    return g.nodes


def build_depth(params, inputs, ctx):
    """Depth Anything 3 (mono). "resolution" is the longest side the model sees (multiple of 14, default 1008);
    the maps come back at the input size. Outputs: "depth" (near = white, percentile-normalised, sky pushed to
    the far end) and "sky" (sky probability, white = sky)."""
    if not inputs.get("image"):
        raise WorkflowError("image is required")
    res = _int(params, "resolution", 1008, 140, 2520)
    if res % 14:
        raise WorkflowError("resolution must be a multiple of 14")
    g = Graph(ctx)
    src = g.add("LoadImage", image=inputs["image"])
    m = g.add("LoadDA3Model", model_name=DEPTH[params["model"]], weight_dtype="default")
    geo = g.add("DA3Inference", da3_model=g.out(m), image=g.out(src), resolution=res,
                resize_method="upper_bound_resize", mode="mono")
    depth = g.add("DA3Render", da3_geometry=g.out(geo), **{"output": "depth", "output.normalization": "v2_style",
                                                           "output.apply_sky_clip": True})
    g.add("SaveImage", images=g.out(depth), filename_prefix=g.prefix("depth"))
    sky = g.add("DA3Render", da3_geometry=g.out(geo), **{"output": "sky_mask", "output.colored": False})
    g.add("SaveImage", images=g.out(sky), filename_prefix=g.prefix("sky"))
    return g.nodes


def build_inpaint(params, inputs, ctx):
    """LaMa fill. The area comes from the "mask" input (white = fill) or, with "auto_mask": "foreground", from a
    BiRefNet matte of the image itself: one job
    for a clean background behind the characters. "grow" widens the area by that many pixels (default 16) so
    edges and soft shadows go too."""
    if not inputs.get("image"):
        raise WorkflowError("image is required")
    auto = params.get("auto_mask")
    if auto not in (None, "foreground"):
        raise WorkflowError('auto_mask must be "foreground"')
    if bool(inputs.get("mask")) == bool(auto):
        raise WorkflowError('give either a mask image or auto_mask="foreground"')
    grow = _int(params, "grow", 16, 0, 256)
    g = Graph(ctx)
    src = g.add("LoadImage", image=inputs["image"])
    if auto:
        mask = _bg_mask(g, src, MODELS["remove_background"][0])
    else:
        mask = g.add("LoadImageMask", image=inputs["mask"], channel="red")
    if grow:
        mask = g.add("GrowMask", mask=g.out(mask), expand=grow, tapered_corners=True)
    out = g.add("KarsparkInpaint", model_name=INPAINT[params["model"]], image=g.out(src), mask=g.out(mask))
    g.add("SaveImage", images=g.out(out), filename_prefix=g.prefix("inpaint"))
    return g.nodes
