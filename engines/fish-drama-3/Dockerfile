# Native ARM64 build of the pinned upstream Fish Speech runtime.
FROM ghcr.io/astral-sh/uv:0.8.15@sha256:a5727064a0de127bdb7c9d3c1383f3a9ac307d9f2d8a391edc7896c54289ced0 AS uv
FROM karspark/comfyui:0.42.4-r21 AS spark-triton
FROM nvidia/cuda@sha256:864500b5c1419e9a5df1ca80e6d8f99a09d083cc7833ec1a1aa71dff7d534a8b
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates ffmpeg libasound2-dev libsox-dev portaudio19-dev python3-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/fish-speech
ENV UV_PYTHON_DOWNLOADS=never UV_NO_SYNC=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
COPY upstream/pyproject.toml upstream/uv.lock upstream/README.md ./
# Use the upstream lock for dependencies and the GB10-compatible Triton from Spark's ComfyUI image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --python /usr/bin/python3 --extra cu129 --no-install-project --no-install-package triton
COPY upstream/fish_speech ./fish_speech
COPY upstream/tools ./tools
ENV PATH="/opt/fish-speech/.venv/bin:$PATH" PYTHONPATH=/opt/fish-speech
RUN touch .project-root
COPY prefix_cache.py ./fish_speech/models/text2semantic/fish_omni/prefix_cache.py
COPY prefix-cache.patch /tmp/prefix-cache.patch
COPY batch-decode.patch batch-worker.patch /tmp/
RUN patch --batch -p1 < /tmp/prefix-cache.patch \
    && patch --batch -p1 < /tmp/batch-decode.patch \
    && patch --batch -p1 < /tmp/batch-worker.patch
COPY batch_decode.py batch_worker.py ./fish_speech/models/text2semantic/fish_omni/

# Use Spark's tested GB10 Triton. Fish Drama 3 uses its JIT kernels directly and does not enable torch.compile.
COPY --from=spark-triton /usr/local/lib/python3.12/site-packages/triton .venv/lib/python3.12/site-packages/triton
COPY --from=spark-triton /usr/local/lib/python3.12/site-packages/triton-3.7.1.dist-info .venv/lib/python3.12/site-packages/triton-3.7.1.dist-info
RUN python -c "import torch, triton; assert triton.__version__ == '3.7.1'" \
    && python tools/api_server.py --help >/dev/null && python tools/api_client.py --help >/dev/null
COPY job_server.py /opt/fish-speech/job_server.py
