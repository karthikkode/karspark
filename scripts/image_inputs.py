"""Fingerprint the repo inputs of the core and engine images used in active modes."""

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LEGACY = json.loads((ROOT / "scripts/legacy-images.json").read_text())

# Keep these groups in sync with the Dockerfile COPYs and their pinned source
# preparation functions. The final Comfy image replaces the r28 adapter.
COMFY_BASE = ("Dockerfile", "extra_model_paths.yaml", "tts", "asr", "speaker", "music", "studio", "karspark_nodes")
HIBANA_BASE = ("Dockerfile", "start.sh", "patches", "patches-nvfp4")


def _sources(tag, builder):
    image, _, version = tag.partition(":")
    if not version:
        raise ValueError(f"missing image version for {tag}")
    files, functions = [], []

    def add(directory, *paths):
        files.extend(ROOT / directory / p for p in paths)

    def require_base(directory, assignment):
        # A stale FROM would build the new label on an old dependency.
        dockerfile = (ROOT / directory / "Dockerfile").read_text()
        base = re.search(r"^FROM (karspark/\S+)$", dockerfile, re.M)
        if not base or assignment.format(base[1]) not in builder:
            raise ValueError(f"{tag}: {directory}/Dockerfile base differs from build-images.sh")

    if image == "karspark/core":
        add("core", "Dockerfile", "requirements.txt", "pyproject.toml", "uv.lock", "karspark")
        add("engines/comfyui/adapter", "workflows.py")
        functions.append("prefetch_core")
    elif image == "karspark/tensorfold-mia":
        add("engines/tensorfold-mia", "Dockerfile", "references.sh", "serve.sh", "LICENSE", "NOTICE")
        functions.append("prefetch_mia")
    elif image == "karspark/nano-gb10":
        add("engines/nano-gb10", "Dockerfile", "LICENSE")
    elif image == "karspark/comfyui":
        add("engines/comfyui", *COMFY_BASE)
        functions.extend(("prefetch_comfyui", "prefetch_indextts", "prefetch_indic_asr", "prefetch_rvm", "prefetch_studio"))
        if f'COMFY_BASE_BUILD="{tag}|' not in builder:
            require_base("engines/ace-music-v1-flash", 'COMFY_BASE_BUILD="{}|')
            add("engines/comfyui", "adapter")
            add("engines/ace-music-v1-flash", "Dockerfile", "run.py", "worker.py")
            add("engines", "indicf5")
            functions.extend(("prefetch_ace_music", "prefetch_indicf5"))
    elif image == "karspark/fish-drama-3":
        add("engines/fish-drama-3", "Dockerfile", "job_server.py", "prefix_cache.py", "prefix-cache.patch",
            "batch-decode.patch", "batch-worker.patch", "batch_decode.py", "batch_worker.py")
        functions.append("prefetch_fish_drama3")
    elif image in ("karspark/hibana-nvfp4", "karspark/hibana-nvfp4-abliterated"):
        add("engines/hibana", *HIBANA_BASE)
        functions.append("prefetch_hibana")
        if image.endswith("-abliterated"):
            require_base("engines/hibana-abliterated", "HIBANA_NVFP4_TAG={}\n")
            add("engines/hibana-abliterated", "Dockerfile", "build_small_nvfp4_moe.py",
                "residual_vectors.py", "residual-vectors.patch", "nvfp4-expert-overlap.patch",
                "nvfp4-small-moe.patch", "test_projection.py")
            add("engines/vllm-looped", "residual_vectors.py")
            functions.append("stage_hibana_abliterated")
    else:
        raise ValueError(f"no build inputs defined for {tag}")
    return files, functions


def digest(tag):
    builder = (ROOT / "scripts/build-images.sh").read_text()
    sources, functions = _sources(tag, builder)
    h = hashlib.sha256()
    for source in sources:
        if source.is_symlink() or not source.exists():
            raise ValueError(f"missing or linked image input {source}")
        for path in sorted(source.rglob("*")) if source.is_dir() else [source]:
            rel = path.relative_to(ROOT)
            if {".dl", ".venv", "__pycache__", ".pytest_cache", "tests"}.intersection(rel.parts):
                continue
            if path.is_symlink():
                raise ValueError(f"linked image input {rel}")
            if path.is_file() and path.name != "README.md":
                h.update(rel.as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    # A change to an upstream revision must invalidate its image even if the
    # tarball is generated outside Git. Unrelated build targets stay reusable.
    for name in functions:
        body = re.search(rf"^{name}\(\) \{{.*?^\}}$", builder, re.M | re.S)
        if not body:
            raise ValueError(f"missing image preparation function {name}")
        h.update(body.group().encode() + b"\0")
    return h.hexdigest()


def verify(tag, image_id, label):
    """Verify a cached or live image, returning its source digest."""
    expected = digest(tag)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id or ""):
        raise ValueError(f"{tag}: missing or invalid Docker image ID")
    if tag in LEGACY:
        matches = not label and LEGACY[tag] == {"id": image_id, "inputs": expected}
    else:
        matches = label == expected
    if not matches:
        raise ValueError(f"{tag}: image ID or build inputs differ. Bump the image revision and commit.")
    return expected


if __name__ == "__main__":
    tag, image_id, label = sys.argv[1:]
    try:
        if not image_id and tag in LEGACY:
            raise ValueError(f"{tag}: pinned image missing. Bump the image revision to rebuild.")
        print(verify(tag, image_id, label) if image_id else digest(tag))
    except ValueError as error:
        sys.exit(str(error))
