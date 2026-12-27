# Adapted from Alzeo v1.70.0 under the MIT license in this directory.
FROM ghcr.io/hasso5703/nano-gb10@sha256:0dda15b22bbdbfdefc7ce8cee96b8b2cc6b6a09584e755714fb01e09070f73bb AS engine
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266 AS runtime
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev gcc g++ git ca-certificates libnuma-dev \
 && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv
COPY --from=engine /opt/alzeo/locks/ /opt/alzeo/locks/
RUN python -m pip --isolated install --disable-pip-version-check --no-cache-dir --no-compile \
        --no-deps --only-binary=:all: --require-hashes -r /opt/alzeo/locks/bootstrap.txt \
 && python -m pip --isolated install --disable-pip-version-check --no-cache-dir --no-compile \
        --no-deps --only-binary=:all: --require-hashes -r /opt/alzeo/locks/runtime.txt
FROM runtime AS server
# Fetch unmodified upstream dependencies from their publishers. Only names and file
# digests approved in the package can enter the runtime. Never unpack an archive tree.
COPY --from=engine /opt/alzeo/manifests/upstream.json /opt/alzeo/manifests/upstream.json
RUN python -IB - <<'PY'
import hashlib
import json
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

root = Path("/opt/mistral5")
pins = Path("/opt/alzeo/manifests/upstream.json").read_bytes()
assert hashlib.sha256(pins).hexdigest() == "cd901187f8bffcda8dcba9d2b6b1c34265e7a90b38ee208d7399317355fac4f5"
files = json.loads(pins)
source = "https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/16916ca8d880553d3fa46e40715654c1b6d2f2c3"
wheel = "https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl"

def download(url, output, cap):
    total = 0
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as data:
        if not data.geturl().startswith("https://"):
            raise ValueError("Insecure download redirect")
        while chunk := data.read(1024 * 1024):
            total += len(chunk)
            if total > cap:
                raise ValueError("Unexpected archive size")
            output.write(chunk)
            digest.update(chunk)
    output.seek(0)
    return digest.hexdigest()

def install(key, data, library):
    size, digest, execute = files[library].pop(key)
    dest = root / key
    assert dest.resolve().is_relative_to(root) and not dest.exists()
    body = data.read(size + 1)
    if len(body) != size or hashlib.sha256(body).hexdigest() != digest:
        raise ValueError(f"Bad upstream file {key}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    dest.chmod(0o755 if execute else 0o644)

with tempfile.TemporaryFile() as archive:
    # Codeload can regenerate a tarball. Verify each member against its pinned contents.
    download(source, archive, 96 * 1024**2)
    with tarfile.open(fileobj=archive, mode="r|gz") as src:
        for member in src:
            key = member.name.partition("/")[2]
            if key in files["mistral"] and member.isfile():
                with src.extractfile(member) as f:
                    install(key, f, "mistral")
with tempfile.TemporaryFile() as archive:
    checksum = download(wheel, archive, 217921424)
    if checksum != "580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a":
        raise ValueError("Unexpected vLLM wheel")
    with zipfile.ZipFile(archive) as src:
        for key in list(files["wheel"]):
            with src.open(key) as f:
                install(key, f, "wheel")
if any(files.values()):
    raise ValueError("Missing upstream runtime files")
PY
# Build FlashInfer's upstream sampling extension once for the GB10.
RUN python -IB - <<'PY'
import os
import shutil
import tempfile

with tempfile.TemporaryDirectory() as work:
    os.environ.update(FLASHINFER_WORKSPACE_BASE=work, FLASHINFER_CUDA_ARCH_LIST="12.1a",
                      MAX_JOBS="2", CUDA_VISIBLE_DEVICES="")
    from flashinfer.jit.sampling import gen_sampling_module

    mod = gen_sampling_module()
    assert mod.name == "sampling" and not mod.is_aot
    mod.build()
    assert "code=sm_121a" in mod.ninja_path.read_text()
    mod.aot_path.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(mod.jit_library_path, mod.aot_path)
    assert mod.is_aot and mod.try_load() is not None
PY
COPY --from=engine /opt/ /opt/
ENV VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1
# NVIDIA ships the aarch64 cuSPARSELt wheel with an internal SBSA tag.
# Check the actual shared library as well as every dependency constraint.
RUN python -IB - <<'PY'
import ctypes
import platform
import subprocess
import sys
from importlib.metadata import distribution

assert platform.machine() == "aarch64"
d = distribution("nvidia-cusparselt-cu13")
lib = ctypes.CDLL(str(d.locate_file("nvidia/cusparselt/lib/libcusparseLt.so.0")))
for i, version in enumerate((0, 8, 1)):
    value = ctypes.c_int(-1)
    assert lib.cusparseLtGetProperty(i, ctypes.byref(value)) == 0 and value.value == version
check = subprocess.run([sys.executable, "-IBm", "pip", "check"], text=True, stdout=subprocess.PIPE)
print(check.stdout, end="")
if check.returncode:
    assert check.returncode == 1 and d.version == "0.8.1"
    assert "Tag: py3-none-manylinux2014_sbsa" in d.read_text("WHEEL")
    assert check.stdout.splitlines() == ["nvidia-cusparselt-cu13 0.8.1 is not supported on this platform"]
PY
RUN test -x /opt/venv/bin/python && test -x /usr/local/cuda/bin/nvcc
RUN test -s /opt/alzeo/start.pyc && cd / && sha256sum --quiet -c /opt/alzeo/manifests/bytecode.sha256
ENTRYPOINT ["/opt/venv/bin/python", "/opt/alzeo/start.pyc"]
