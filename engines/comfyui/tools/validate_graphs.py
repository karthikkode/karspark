#!/usr/bin/env python3
"""Offline check of the adapter's graphs with ComfyUI's own validator: node types, input names and types,
links, and that every model file name resolves under ~/models. Loads no weights and never touches the GPU,
so it is safe to run while another model owns the Spark.

  scripts/validate-comfy-graphs.sh   (copies the working tree to the Spark and runs this in the image)
"""
import asyncio
import os
import subprocess
import sys

sys.path.insert(0, "/opt/comfyui")
# Appended, not prepended: the adapter has its own server.py, which must not shadow ComfyUI's.
sys.path.append(os.environ.get("ADAPTER_DIR", "/opt/adapter"))
sys.argv = [sys.argv[0], "--cpu", "--extra-model-paths-config", "/opt/comfyui/extra_model_paths.yaml"]

import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
from comfy.cli_args import args  # noqa: E402,F401  (parses the argv above)
import folder_paths  # noqa: E402
import utils.extra_config  # noqa: E402

utils.extra_config.load_extra_path_config("/opt/comfyui/extra_model_paths.yaml")
# The adapter's layout: ComfyUI's input folder is the jobs folder, inputs live in <job>/in/.
IN = "/tmp/jobs/j1/in"
os.makedirs(IN, exist_ok=True)
folder_paths.set_input_directory("/tmp/jobs")

import execution  # noqa: E402
import nodes  # noqa: E402
import workflows  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.append(os.environ.get("NODES_PARENT", "/opt"))
import karspark_nodes  # noqa: E402

for name in ("ref1.png", "ref2.png"):
    Image.new("RGB", (832, 1216), "white").save(f"{IN}/{name}")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=640x360:d=1:r=24", "-f", "lavfi",
                "-i", "sine=d=1", "-shortest", f"{IN}/clip.mp4"], check=True)

subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=2.3:r=44100", "-ac", "1",
                f"{IN}/speech.wav"], check=True)

R1, R2, CLIP, SPEECH = "j1/in/ref1.png", "j1/in/ref2.png", "j1/in/clip.mp4", "j1/in/speech.wav"
CASES = [
    ("flux2 text-to-image", "image", {"prompt": "a cat", "size": "1024x1536"}, {}),
    ("flux2 2 refs (turbo)", "image", {"prompt": "the girl from image 1 in the outfit from image 2"},
     {"reference_images": [R1, R2]}),
    ("flux2 base 20 steps", "image", {"prompt": "a cat", "turbo": False}, {"reference_images": [R1]}),
    ("flux3-klein text-to-image", "image", {"model": "flux3-klein", "prompt": "a cat", "size": "1280x704"}, {}),
    ("flux3-klein 2 refs", "image", {"model": "flux3-klein", "prompt": "the girl from image 1 in image 2"},
     {"reference_images": [R1, R2]}),
    ("qwen image->layers", "layers", {"layers": 4}, {"image": R1}),
    ("qwen text->layers", "layers", {"prompt": "a cafe", "size": "640x640"}, {}),
    ("ltx t2v (silent)", "video", {"prompt": "a train crossing a bridge at dusk", "size": "1280x704"}, {}),
    ("ltx i2v (sfx)", "video", {"prompt": "she turns and smiles", "audio": "sfx"}, {"first_frame": R1}),
    ("ltx first+last frame", "video", {"prompt": "she walks to the door"}, {"first_frame": R1, "last_frame": R2}),
    ("talking keyframe", "talking_video", {"prompt": "she says hi", "size": "576x1024"},
     {"image": R1, "audio": SPEECH}),
    ("talking first+last", "talking_video", {"prompt": "he laughs", "speaker": "the man"},
     {"image": R1, "last_frame": R2, "audio": SPEECH}),
    ("talking re-sync endpoints", "talking_video", {"prompt": "she talks"}, {"video": CLIP, "audio": SPEECH}),
    ("upscale seedvr2-7b", "upscale_image", {"scale": 4}, {"image": R1}),
    ("upscale seedvr2-7b-sharp", "upscale_image", {"model": "seedvr2-7b-sharp"}, {"image": R1}),
    ("upscale flux2-refine", "upscale_image", {"model": "flux2-refine", "prompt": "anime girl"}, {"image": R1}),
    ("upscale esrgan-anime", "upscale_image", {"model": "esrgan-anime", "scale": 4}, {"image": R1}),
    ("video upscale seedvr2-3b", "upscale_video", {}, {"video": CLIP}),
    ("video upscale seedvr2-7b", "upscale_video", {"model": "seedvr2-7b", "scale": 1.5}, {"video": CLIP}),
    ("video upscale esrgan-anime x3", "upscale_video", {"model": "esrgan-anime", "scale": 3}, {"video": CLIP}),
    ("video upscale esrgan-animevideo x4", "upscale_video", {"model": "esrgan-animevideo", "scale": 4}, {"video": CLIP}),
    ("remove background birefnet", "remove_background", {}, {"image": R1}),
    ("depth da3-mono-large", "depth", {"resolution": 504}, {"image": R1}),
    ("inpaint lama, mask image", "inpaint", {"grow": 8}, {"image": R1, "mask": R2}),
    ("inpaint lama, auto foreground", "inpaint", {"auto_mask": "foreground"}, {"image": R1}),
]
SPEECH_CASES = [   # (label, params, inputs, should be rejected)
    ("speech narrator", {"text": "Once upon a time."}, {}, False),
    ("speech own voice", {"text": "Hello.", "lang": "en"}, {"voice": "j1/in/voice.wav"}, False),
    ("speech no text", {"text": " "}, {}, True),
    ("speech unknown voice", {"text": "Hi.", "voice": "nobody"}, {}, True),
]
TRANSCRIPTION_CASES = [
    ("ASR English", {"language": "en"}, {"audio": "j1/in/audio.wav"}, False),
    ("ASR Telugu/mixed", {"language": "te"}, {"audio": "j1/in/audio.wav"}, False),
    ("ASR Hindi/mixed", {"language": "hi"}, {"audio": "j1/in/audio.wav"}, False),
    ("ASR no language", {}, {"audio": "j1/in/audio.wav"}, True),
    ("ASR no audio", {"language": "te"}, {}, True),
    ("ASR unknown language", {"language": "auto"}, {"audio": "j1/in/audio.wav"}, True),
]
SPEAKER_CASES = [
    ("speaker takes", {}, {"reference": "j1/in/reference.wav", "takes": ["j1/in/takes_0.wav"]}, False),
    ("speaker labels+window", {"labels": ["s37"], "window_s": 2, "hop_s": 1},
     {"reference": "j1/in/reference.wav", "takes": ["j1/in/takes_0.wav"]}, False),
    ("speaker no reference", {}, {"takes": ["j1/in/takes_0.wav"]}, True),
    ("speaker no takes", {}, {"reference": "j1/in/reference.wav"}, True),
    ("speaker hop > window", {"hop_s": 5}, {"reference": "j1/in/reference.wav", "takes": ["j1/in/t.wav"]}, True),
]
CTX = {"job_dir": "/tmp/jobs/j1", "run_id": "check", "out": "j1/out"}


async def main():
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    nodes.NODE_CLASS_MAPPINGS.update(karspark_nodes.NODE_CLASS_MAPPINGS)
    from check_sampler import check_sampler
    check_sampler()
    bad = 0
    for label, kind, params, inputs in CASES:
        graph = workflows.build(kind, {**params, "seed": 1}, inputs, CTX)
        ok, err, outputs, node_errors = (await execution.validate_prompt("check", graph, None))[:4]
        print(f"{'OK  ' if ok else 'FAIL'} {label:<24} {len(graph)} nodes")
        if not ok:
            bad += 1
            print("     ", err)
            for nid, e in node_errors.items():
                print("     ", nid, graph[nid]["class_type"], e.get("errors"))
    # Speech uses workers. Validate their specs alongside the ComfyUI graphs.
    for label, params, inputs, want_error in SPEECH_CASES:
        try:
            spec = workflows.build("speech", {**params, "seed": 1}, inputs, CTX)
            ok = not want_error and spec["speech"] and spec["text"] and spec["voice"].endswith(".wav")
        except workflows.WorkflowError:
            ok = want_error
        print(f"{'OK  ' if ok else 'FAIL'} {label:<24} spec")
        bad += not ok
    for label, params, inputs, want_error in TRANSCRIPTION_CASES:
        try:
            spec = workflows.build("transcription", params, inputs, CTX)
            ok = not want_error and spec["transcription"] and spec["language"] in ("en", "te", "hi")
        except workflows.WorkflowError:
            ok = want_error
        print(f"{'OK  ' if ok else 'FAIL'} {label:<24} spec")
        bad += not ok
    for label, params, inputs, want_error in SPEAKER_CASES:
        try:
            spec = workflows.build("speaker_similarity", params, inputs, CTX)
            ok = not want_error and spec["speaker_similarity"] and spec["takes"][0].startswith("/jobs/")
        except workflows.WorkflowError:
            ok = want_error
        print(f"{'OK  ' if ok else 'FAIL'} {label:<24} spec")
        bad += not ok
    spec = workflows.build("studio_video", {}, {"video": CLIP, "background": R1}, CTX)
    studio_ok = (spec["video"] == "/jobs/" + CLIP and spec["background"] == "/jobs/" + R1
                 and spec["model"] == "rvm-mobilenetv3" and spec["grade"] == "neutral"
                 and spec["lighting_match"] == "auto" and spec["background_scale"] == 1.0)
    print(f"{'OK  ' if studio_ok else 'FAIL'} studio video worker      spec")
    bad += not studio_ok
    music = workflows.build("music", {"prompt": "quiet synth pulse"}, {}, CTX)
    music_ok = (music["model"] == "acestep-v15-xl-base" and music["duration"] == 25 and music["seed"] == 0
                and music["bpm"] is None and music["keyscale"] is None)
    for extra in ({"duration": 31}, {"seed": True}, {"bpm": 0}, {"keyscale": "H minor"}, {"lyrics": "sung"}):
        try:
            workflows.build("music", {"prompt": "sparse piano", **extra}, {}, CTX)
            music_ok = False
        except workflows.WorkflowError:
            pass
    print(f"{'OK  ' if music_ok else 'FAIL'} ACE-Step music worker    spec")
    bad += not music_ok
    flash = workflows.build("music", {"prompt": "piano", "model": "ace-music-v1-flash",
                                      "duration": 36, "abc_score": "K:Dm\nD4 F4 |"}, {}, CTX)
    flash_ok = (flash["duration"] == 36 and flash["model"] == "ace-music-v1-flash"
                and flash["abc_score"] == "K:Dm\nD4 F4 |")
    print(f"{'OK  ' if flash_ok else 'FAIL'} ACE Music Flash worker   spec")
    bad += not flash_ok
    bad += check_prepare_talk()
    sys.exit(1 if bad else 0)


def check_prepare_talk():
    """The adapter's audio fitting: frame count, cut and padding, on the files made above (CPU only)."""
    import importlib.util
    import wave
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("adapter_server", os.path.join(
        os.environ.get("ADAPTER_DIR", "/opt/adapter"), "server.py"))
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    srv.JOBS = Path("/tmp/jobs")
    bad = 0
    for label, params, inputs, want in [
            ("talk audio 2.3 s @24", {}, {"audio": SPEECH}, (57, 2.3333)),
            ("talk audio from 1 s", {"audio_start": 1.0}, {"audio": SPEECH}, (33, 1.3333)),
            ("talk re-sync 1 s clip", {}, {"video": CLIP, "audio": SPEECH}, (17, 0.6667))]:
        ctx = dict(CTX)
        out = srv.prepare_talk(Path("/tmp/jobs/j1"), params, inputs, ctx)
        with wave.open(f"/tmp/jobs/{out['audio']}") as w:
            secs = w.getnframes() / w.getframerate()
        ok = ctx["talk"]["frames"] == want[0] and abs(secs - want[1]) < 1e-3 and ctx["talk"]["audio_start"] == 0
        print(f"{'OK  ' if ok else 'FAIL'} {label:<24} {ctx['talk']['frames']} frames, {secs:.4f} s audio")
        bad += not ok
    try:
        srv.prepare_talk(Path("/tmp/jobs/j1"), {"audio_start": 3}, {"audio": SPEECH}, dict(CTX))
        print("FAIL talk start past the end   accepted")
        bad += 1
    except workflows.WorkflowError:
        print("OK   talk start past the end   rejected")
    return bad


asyncio.run(main())
