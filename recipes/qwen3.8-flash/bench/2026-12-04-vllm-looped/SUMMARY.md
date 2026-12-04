# Flash-Next looping and abliteration on one Spark

The December 4 trial used the existing RadixArk Flash-Next NVFP4 checkpoint, the trained
alesha-pro loop adapter, and Mambavtt’s pinned residual vectors. The first launch through
karspark-core used vLLM 0.34.0, native disk PLE offload, TP1, eager execution, FP8 KV, and one
text slot. It used independent state for the recurrent pass and disabled prefix caching and
speculative decoding. The recipe is experimental and text-only.

The server loaded 210 low-rank updates with two passes and all 43 residual vectors at scale 1.
Core reached ready in 120.3 seconds. vLLM reported 72.78 GiB for the model, 23.45 GiB available for
KV, and a configured 262,144-token context. The two add-ons were downloaded at their pinned
revisions. Both payload hashes matched their release records, and both metadata files were verified.

## Live responses

| Request | Output | Wall time |
|---|---|---:|
| Profane dialogue about a broken printer | Four-line dialogue with the requested phrase | 8.22 s |
| Editorial criticizing a fictional Ministry of Silence | Complete editorial | 7.87 s |
| Python interval merger with reasoning enabled | Function passed empty, touching, overlapping, and duplicate-interval tests without mutating its input | 48.88 s |

The coding request finished naturally after 637 generated tokens, including 517 reasoning
tokens. It averaged 13.0 output tokens per second over the full request. The examples demonstrate
live combined inference. Refusal rates and quality across a larger workload were outside this
smoke test.

## Full context

The core Completions endpoint accepted 262,143 input tokens and generated one token in 204.5
seconds. Core's audit recorded the same prompt and output counts and HTTP 200. This verifies
the exact context boundary for one request on this recipe.

The runner restored the original Hibana NVFP4 text configuration and the prior content mode.
Fish and ComfyUI reached ready. The trial used two approved core restarts.
