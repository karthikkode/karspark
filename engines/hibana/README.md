# Hibana Flash Next

`karspark/hibana:1.4.0-r3` builds the pinned Hibana engine with the patch stack and launch settings from Ultrafast v1.4.0. The CUDA 13 developer image and uv binary are digest-pinned. `scripts/build-images.sh --hibana` prefetches both source archives. The `hibana-deps` stage syncs Hibana’s locked runtime dependencies with a persistent uv cache and omits the optional FlashInfer prebuilt kernel cache. [Hibana source](https://github.com/sharar-project/hibana/tree/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb) · [Hibana lockfile](https://github.com/sharar-project/hibana/blob/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb/uv.lock) · [Ultrafast v1.4.0](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/tree/cb6380455a368ba9d68faea9a3582fa046fa5f5d)

FlashInfer 0.6.17 packages the CUDA sources and compiles missing kernels locally with `nvcc` and Ninja. Source inspection confirms the FlashAttention 2 and cuBLAS/CUTLASS paths selected by this recipe use local JIT. Hibana warms the GPU paths before capturing CUDA graphs. First use can take longer and consume host memory while the weights are loaded. `MAX_JOBS=2` limits compiler concurrency, and the persistent `/root/.cache` mount retains the compiled kernels for later starts. Cold startup and request compatibility still need Spark verification. [FlashInfer source packaging](https://github.com/flashinfer-ai/flashinfer/blob/v0.6.17/build_backend.py#L977-L1011) · [FlashInfer JIT](https://github.com/flashinfer-ai/flashinfer/blob/v0.6.17/flashinfer/jit/core.py#L275-L294) · [Hibana graph warmup](https://github.com/sharar-project/hibana/blob/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb/hibana/engine/graph_set.py#L22-L33)

The image carries the upstream [split-K sparse-attention fix](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/blob/f87b8dc938de2b756e37cffe4085dc281fb060b7/patches/0028-qsa-empty-split-merge.patch) for [issue #31](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/31). It masks empty splits in a mixed-length batch so that stale NaNs cannot corrupt the output. The patch includes upstream’s GPU regression. Captured sparse graphs stay enabled.

Core starts the foreground server on container port 8000 and publishes it on Spark loopback. The server exits on engine-thread failure so core can observe the crash. The candidate uses the `fast` profile, the v1.1 distilled draft and acceptance settings, four parallel requests, a 262,144-token limit, and vision. The SSD prefix tier is disabled for the trial. Clients use OpenAI Chat Completions or Anthropic Messages through core, and can control thinking per request. Send images as inline base64. OpenAI Responses requires an adapter.

| Read-only mount | Required contents |
| --- | --- |
| `/model/base` | RadixArk NVFP4 revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594` in the flat `fetch-model.sh` layout |
| `/model/w3` | Yemara W3 revision `5c4c62a62853caebea8cedda7fbed952efa1effe`, including its manifest and safetensors shards |
| `/model/draft` | Preston Logan MTP revision `cd86f87746e3bd7a44404a5e12e541646cff82c5`, with both state dicts converted to `mtp-t35-overlap-body.safetensors` and `mtp-t35-overlap-w3exp.safetensors` using `scripts/convert-weights.sh` with the `tensors` check |

Each mount retains its `HF_REVISION` receipt. The launcher creates a container-local symlink to the base mount for the loader’s snapshot lookup. The engine reads the preconverted draft safetensors directly. The persistent `/root/.cache` mount holds JIT kernel artifacts only.

`scripts/build-images.sh --hibana-deps` fills the locked dependency cache. A full `scripts/build-images.sh --hibana` reuses that stage.

`scripts/build-images.sh --hibana-nvfp4-cache` fills the `fused_moe_120` kernel cache from the hybrid
image in a CPU-only container. It reuses partial object files in the shared FlashInfer build directory.
Run it with the hybrid stopped and at least 54 GiB of available host memory. The serving image uses
the same FlashInfer version, architecture and kernel cache mount.

The [December 3 Spark trial](../../recipes/qwen3.8-flash/bench/2026-12-03-hibana-paired/SUMMARY.md) reached readiness in 339.6 s on the first launch with local JIT. The run completed 48 speed requests and 30 scored checks.

## NVFP4 routed experts

`scripts/build-images.sh --hibana-nvfp4` builds `karspark/hibana-nvfp4:1.4.0-r2` for
`qwen3.8-flash:hibana-nvfp4`. It uses the same model mounts, offline launcher, and JIT cache.
`HIBANA_FLASHNEXT_EXPERTS=nvfp4` selects the RadixArk routed expert weights while `fast` retains W3
decode projections and the distilled MTP draft. NVFP4 adds about 17.2 GiB of resident expert weights.
The text recipe supplies `CONTEXT=262144` and `PARALLEL=8`, with verify depths of seven, six, and four
at batches of two, four, and eight. Eight request slots share the auto-sized KV pool. The r2 API patch
keeps Chat Completions thinking off by default, honours explicit effort, includes both OpenCode and
native reasoning fields, and exposes `qwen3.8-flash` as the stream model name. [Pinned model loader](https://github.com/sharar-project/hibana/blob/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb/hibana/model/flashnext/model.py#L97-L110) · [Weight sizing](https://github.com/sharar-project/hibana/blob/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb/docs/w3-calibration.md#routed-experts-flash-next)

The NVFP4 stage inherits the split-K attention fix and adds both upstream routed-expert fixes. Budgeted CUDA graph routing fills unused expert slots with distinct IDs in real and padded rows, which avoids NaNs in FlashInfer NVFP4 MoE. [Distinct-expert fix](https://github.com/sharar-project/hibana/commit/df5c1c2043c422b0177e1c1b686dab13c0d909c3) · [Padded-row fix](https://github.com/sharar-project/hibana/commit/615f2a5c0251fd38ca576b99d92281d79a1f1ef1)
