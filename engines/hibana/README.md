# Hibana Flash Next

`karspark/hibana:1.4.0-r2` builds the pinned Hibana engine with the patch stack and launch settings from Ultrafast v1.4.0. The CUDA 13 developer image and uv binary are digest-pinned, and dependencies come from Hibana’s `uv.lock`. [Hibana source](https://github.com/sharar-project/hibana/tree/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb) · [Ultrafast v1.4.0](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/tree/cb6380455a368ba9d68faea9a3582fa046fa5f5d)

`scripts/build-images.sh --hibana` prefetches the source archives and the locked ARM64 `flashinfer-jit-cache` wheel. The Docker build syncs the other locked packages with a persistent uv cache. It checks the wheel’s SHA-256 against the lock, installs it offline, and checks that the virtual environment contains version `0.6.17+cu130`. [Hibana lockfile](https://github.com/sharar-project/hibana/blob/d474b74d5a892b2cd1cc8fc50cb17946e2a539bb/uv.lock)

The image carries the upstream [split-K sparse-attention fix](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/blob/f87b8dc938de2b756e37cffe4085dc281fb060b7/patches/0028-qsa-empty-split-merge.patch) for [issue #31](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/31). It masks empty splits in a mixed-length batch so that stale NaNs cannot corrupt the output. The patch includes upstream’s GPU regression. Captured sparse graphs stay enabled.

Core starts the foreground server on container port 8000 and publishes it on Spark loopback. The server exits on engine-thread failure so core can observe the crash. The candidate uses the `fast` profile, the v1.1 distilled draft and acceptance settings, four parallel requests, a 262,144-token limit, and vision. The SSD prefix tier is disabled for the trial. The vision endpoint accepts inline base64 images. Thinking can be controlled per request.

| Read-only mount | Required contents |
| --- | --- |
| `/model/base` | RadixArk NVFP4 revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594` in the flat `fetch-model.sh` layout |
| `/model/w3` | Yemara W3 revision `5c4c62a62853caebea8cedda7fbed952efa1effe`, including its manifest and safetensors shards |
| `/model/draft` | Preston Logan MTP revision `cd86f87746e3bd7a44404a5e12e541646cff82c5`, with both state dicts converted to `mtp-t35-overlap-body.safetensors` and `mtp-t35-overlap-w3exp.safetensors` using `scripts/convert-weights.sh` with the `tensors` check |

Each mount retains its `HF_REVISION` receipt. The launcher creates a container-local symlink to the base mount for the loader’s snapshot lookup. The engine reads the preconverted draft safetensors directly. The persistent `/root/.cache` mount holds JIT kernel artifacts only.

`scripts/build-images.sh --hibana-deps` can fill the locked dependency cache while the FlashInfer wheel transfers. It builds only the `hibana-deps` stage. A full `scripts/build-images.sh --hibana` reuses that stage and installs the verified wheel.
