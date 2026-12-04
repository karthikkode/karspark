FROM karspark/hibana-nvfp4:1.4.0-r2

WORKDIR /opt/hibana
COPY .dl/pinned_residual_vectors.py hibana/model/flashnext/pinned_residual_vectors.py
COPY residual_vectors.py hibana/model/flashnext/residual_vectors.py
COPY residual-vectors.patch /opt/karspark/residual-vectors.patch
COPY test_projection.py /opt/karspark/test_projection.py
RUN git apply /opt/karspark/residual-vectors.patch \
    && python -m compileall -q hibana/model/flashnext \
    && python /opt/karspark/test_projection.py
