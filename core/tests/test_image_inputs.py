"""Release image provenance checks run offline, with no Docker or Spark access."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


REPO = Path(__file__).resolve().parents[2]
CORE = "karspark/core:0.1.0-r9999"
IMAGE = "sha256:" + "f" * 64


@pytest.fixture
def images(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import image_inputs
    return image_inputs


def test_new_images_require_matching_label(images):
    expected = images.digest(CORE)
    assert images.verify(CORE, IMAGE, expected) == expected
    for tag, image, label in [(CORE, IMAGE, ""), (CORE, IMAGE, "bad"), (CORE, "", expected),
                              ("karspark/unknown:v1", IMAGE, expected)]:
        with pytest.raises(ValueError):
            images.verify(tag, image, label)


def test_legacy_pin_requires_both_id_and_source(images, monkeypatch):
    expected = images.digest(CORE)
    monkeypatch.setitem(images.LEGACY, CORE, {"id": IMAGE, "inputs": expected})
    assert images.verify(CORE, IMAGE, "") == expected
    with pytest.raises(ValueError):
        images.verify(CORE, "sha256:" + "0" * 64, expected)
    monkeypatch.setitem(images.LEGACY[CORE], "inputs", "0" * 64)
    with pytest.raises(ValueError):
        images.verify(CORE, IMAGE, "")


def test_shared_source_changes_only_affected_images(images, monkeypatch):
    builder = (REPO / "scripts/build-images.sh").read_text()
    base = re.search(r'COMFY_BASE_BUILD="([^|]+)', builder)[1]
    overlay = re.search(r'COMFY_BUILD="([^|]+)', builder)[1]
    tags = (base, overlay, CORE, "karspark/fish-drama-3:test", "karspark/hibana-nvfp4:test",
            "karspark/hibana-nvfp4-abliterated:test")
    before = {tag: images.digest(tag) for tag in tags}
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: original(p) + (b"x" if p == changed else b""))
    for name, affected in [
        ("engines/comfyui/adapter/workflows.py", {overlay, CORE}),
        ("engines/comfyui/asr/worker.py", {base, overlay}),
        ("engines/indicf5/worker.py", {overlay}),
        ("engines/indicf5/runtime.sha256", {overlay}),
        ("engines/hibana/start.sh", set(tags[-2:])),
        ("engines/fish-drama-3/job_server.py", {tags[3]}),
        ("core/uv.lock", {CORE}),
    ]:
        changed = REPO / name
        assert {tag for tag in tags if images.digest(tag) != before[tag]} == affected


def test_builder_rejects_force_and_unverified_cache(tmp_path, images):
    # Isolated archive with a synthetic image tag and a fake SSH executable.
    for directory in ("scripts", "core", "engines/comfyui/adapter"):
        (tmp_path / directory).mkdir(parents=True)
    for name in ("scripts/build-images.sh", "scripts/image_inputs.py", "scripts/legacy-images.json",
                 "core/requirements.txt", "core/uv.lock", "core/pyproject.toml", "core/Dockerfile",
                 "engines/comfyui/adapter/workflows.py"):
        shutil.copy2(REPO / name, tmp_path / name)
    shutil.copytree(REPO / "core/karspark", tmp_path / "core/karspark")
    builder = tmp_path / "scripts/build-images.sh"
    builder.write_text(re.sub(r'CORE_BUILD="[^|]+', f'CORE_BUILD="{CORE}', builder.read_text()))
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\nprintf "%s %s\\n" "$ID" "$LABEL"\n')
    ssh.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", KARSPARK_RELEASE_COMMIT="a" * 40,
               ID=IMAGE, LABEL=images.digest(CORE))

    def build(option):
        return subprocess.run([builder, option], env=env, text=True, capture_output=True)

    assert build("--force").returncode == 2
    result = build("--fish-batch")
    assert f"have  {CORE}" in result.stdout
    assert result.returncode and "fish-drama-3" in result.stderr
    (tmp_path / "core/karspark/uncommitted.py").write_text("extra = True")
    result = build("--fish-batch")
    assert result.returncode and CORE in result.stderr and "have  " not in result.stdout

    # No cache entry for the core tag. Capture the Docker command instead of
    # running it, then stop at the intentionally mismatched Fish image.
    (tmp_path / "core/karspark/uncommitted.py").unlink()
    ssh.write_text("""#!/bin/sh
case "$2" in
  *'docker image ls'*'karspark/core:'*) exit 0 ;;
  *'docker image ls'*) echo "$ID" ;;
  *'tar -C'*) cat >/dev/null ;;
  *'docker build'*) echo "$2" ;;
esac
""")
    env["UV_OFFLINE"] = "1"
    result = build("--fish-batch")
    assert f"--label karspark.inputs={env['LABEL']} -t {CORE}" in result.stdout
    assert (tmp_path / "core/requirements.txt").read_bytes() == (REPO / "core/requirements.txt").read_bytes()
