FROM karspark/hibana-nvfp4:1.4.0-r2

WORKDIR /opt/hibana
COPY .dl/pinned_residual_vectors.py hibana/model/flashnext/pinned_residual_vectors.py
COPY residual_vectors.py hibana/model/flashnext/residual_vectors.py
COPY residual-vectors.patch /opt/karspark/residual-vectors.patch
COPY nvfp4-expert-overlap.patch /opt/karspark/nvfp4-expert-overlap.patch
COPY nvfp4-small-moe.patch /opt/karspark/nvfp4-small-moe.patch
COPY .dl/qf_moe.cu .dl/qf-LICENSE /opt/karspark/
COPY build_small_nvfp4_moe.py /opt/karspark/build_small_nvfp4_moe.py
COPY test_projection.py /opt/karspark/test_projection.py
RUN git apply /opt/karspark/residual-vectors.patch \
    && git apply /opt/karspark/nvfp4-expert-overlap.patch \
    && git apply /opt/karspark/nvfp4-small-moe.patch \
    && python /opt/karspark/build_small_nvfp4_moe.py \
    && python -m compileall -q hibana/model/flashnext \
    && python /opt/karspark/test_projection.py
