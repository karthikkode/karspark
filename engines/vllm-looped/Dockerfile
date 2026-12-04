# vLLM 0.34.0, linux/arm64. Native Qwen4Exp disk PLE offload keeps the
# n-gram table on NVMe instead of pinning it in the Spark's unified memory.
FROM vllm/vllm-openai@sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16

COPY .dl/loopedqwen_next-0.1.0-py3-none-any.whl /tmp/loopedqwen_next-0.1.0-py3-none-any.whl
RUN --mount=type=bind,source=test_residual_vectors.py,target=/tmp/test_residual_vectors.py \
    env -u UV_OVERRIDE uv pip install --system --offline --no-deps /tmp/loopedqwen_next-0.1.0-py3-none-any.whl \
    && rm /tmp/loopedqwen_next-0.1.0-py3-none-any.whl \
    && python3 -c "from importlib.metadata import distribution, version; assert version('vllm').split('+', 1)[0] == '0.34.0'; assert any(e.group == 'vllm.general_plugins' and e.name == 'looped_qwen4_exp' for e in distribution('loopedqwen-next').entry_points)" \
    && PYTHONPATH="$(python3 -c 'from importlib.util import find_spec; print(find_spec("vllm_looped_qwen4_exp").submodule_search_locations[0])')" \
       python3 /tmp/test_residual_vectors.py -v
