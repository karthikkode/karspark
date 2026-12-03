FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d AS hibana-deps

COPY --from=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 /uv /usr/local/bin/uv

ARG HIBANA_COMMIT=d474b74d5a892b2cd1cc8fc50cb17946e2a539bb
ARG ULTRAFAST_COMMIT=cb6380455a368ba9d68faea9a3582fa046fa5f5d

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

WORKDIR /opt/hibana
COPY .dl/hibana-${HIBANA_COMMIT}.tar.gz /tmp/hibana.tar.gz
RUN --mount=type=cache,id=karspark-hibana-uv,target=/root/.cache/uv,sharing=locked \
    tar -xzf /tmp/hibana.tar.gz --strip-components=1 "hibana-${HIBANA_COMMIT}/" \
    && rm /tmp/hibana.tar.gz \
    && UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=6 uv sync --frozen --no-install-package flashinfer-jit-cache

FROM hibana-deps

# The Spark's build network timed out fetching this wheel. Use the exact artifact and hash from uv.lock.
RUN --mount=type=bind,source=.dl,target=/mnt/hibana-build,readonly \
    wheel=/mnt/hibana-build/flashinfer_jit_cache-0.6.17+cu130-cp39-abi3-manylinux_2_28_aarch64.whl \
    && printf '%s  %s\n' 889c1a1c98a22881035c2508d458f1552750151e37b70ea6f578c54816f0b4b1 "$wheel" | sha256sum --check --strict - \
    && uv pip install --no-cache --offline --no-deps --python .venv/bin/python "$wheel" \
    && .venv/bin/python -c "from importlib.metadata import version; assert version('flashinfer-jit-cache') == '0.6.17+cu130'"

COPY .dl/ultrafast-${ULTRAFAST_COMMIT}.tar.gz /tmp/ultrafast.tar.gz
RUN prefix="Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast-${ULTRAFAST_COMMIT}" \
    && mkdir -p /opt/ultrafast \
    && tar -xzf /tmp/ultrafast.tar.gz -C /opt/ultrafast --strip-components=1 \
        "$prefix/patches" "$prefix/tools/serve.sh" "$prefix/LICENSE" "$prefix/NOTICE" \
    && rm /tmp/ultrafast.tar.gz

COPY patches/ /opt/karspark/patches/
RUN for patch in /opt/ultrafast/patches/[0-9]*.patch /opt/karspark/patches/*.patch; do \
        git apply "$patch" || exit 1; \
    done \
    && sed -i 's|head_dir=${HIBANA_RESULTS:-/data}/w3-checkpoints|head_dir=/model/draft|; s/mtp-t35-overlap-body\.pt/mtp-t35-overlap-body.safetensors/g; s/mtp-t35-overlap-w3exp\.pt/mtp-t35-overlap-w3exp.safetensors/g' /opt/ultrafast/tools/serve.sh \
    && grep -q 'head_dir=/model/draft' /opt/ultrafast/tools/serve.sh \
    && grep -q 'HIBANA_MTP_WEIGHTS=.*\.safetensors' /opt/ultrafast/tools/serve.sh \
    && grep -q 'HIBANA_MTP_W3_EXPERTS_PATH=.*\.safetensors' /opt/ultrafast/tools/serve.sh

ENV PATH=/opt/hibana/.venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TRITON_CACHE_DIR=/root/.cache/triton
RUN hibana --help >/dev/null \
    && python -m compileall -q hibana \
    && python /opt/ultrafast/patches/test_0001_tool_args_anyof.py \
    && python /opt/ultrafast/patches/test_0010_request_logging.py \
    && python -c "import importlib.metadata as m; assert m.version('torch').startswith('2.13.0') and 'cu130' in m.version('torch')"

COPY --chmod=755 start.sh /opt/karspark/start.sh
ENTRYPOINT ["/opt/karspark/start.sh"]
