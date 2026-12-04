# Titus and alesha-pro Flash-Next loop adapters on Spark

The experimental `vllm-looped-titus` recipe mounts the merged Jason Titus checkpoint at
`sliderforthewin/Looped-Qwen3.8-Flash-Next@e494c4da2b1461e128e3034f1a006148dbd50d9f`.
The download was 280,990,760 bytes and its SHA-256 matched the release metadata.
Both recipes use the same RadixArk NVFP4 base, two loop passes, 43 Mambavtt residual vectors
at scale 1, native MTP with three draft tokens and standard rejection, full decode CUDA graphs,
and a single active text slot. The Titus recipe uses the existing vLLM r2 image.

The control is the saved alesha-pro MTP trial. The coding harness compares the same three request
hashes and runs the same 25 functional checks. It requests `xhigh` reasoning, temperature 0.7,
top-p 0.9, top-k 20, seed 42, and a 6,144-token output cap. Decode rates use completion-token
usage, including reasoning, and time from first to last generated chunk.
[Control trial](../2026-12-04-vllm-looped-speed/SUMMARY.md) · [Coding harness](../../../../bench/flash-next/CODING.md)

## Overlay and smoke checks

The Titus engine reached ready in 180.7 seconds. It reported two passes, 210 attached LoRAs,
43 residual vectors at scale 1, and full CUDA graph replay for four-token target verification.
Both configurations supplied the requested phrases in benign fiction and criticism prompts.
The greedy copy answers matched exactly and the arithmetic answers differed only in whitespace.

## Matched coding results

| Loop adapter | Median decode tok/s | Range tok/s | Completion tokens | Reasoning tokens | Wall seconds | Checks |
|---|---:|---:|---:|---:|---:|---:|
| alesha-pro | 21.87 | 21.57–22.29 | 4,870 | 4,174 | 240.26 | 25/25 |
| Titus merged | 22.52 | 21.67–22.88 | 5,947 | 5,183 | 282.86 | 25/25 |

| Task | Prompt tokens | alesha-pro tokens / wall seconds | Titus tokens / wall seconds |
|---|---:|---:|---:|
| Rolling activity | 194 | 591 / 27.55 | 528 / 23.58 |
| Free intervals | 294 | 1,505 / 71.12 | 2,961 / 132.09 |
| Ordered dispatch | 17,252 | 2,774 / 141.58 | 2,458 / 127.19 |

The Titus arm decoded 3.0% faster at the median and generated 22.1% more tokens. It finished
two tasks sooner and took 17.7% longer across all three. The free-intervals result accounted
for the total wall-time increase. These measurements cover one sampled response per prompt
and recipe, with both arms getting every functional check right.

The five smoke requests and three coding requests produced 4,081 accepted draft tokens out of
7,626 for Titus (53.5%) and 3,403 out of 6,504 for alesha-pro (52.3%). The counters exclude the
context-boundary probe.

## Context boundary

Titus accepted the same 262,143 raw input IDs as the alesha-pro trial and produced one output
token through core's Completions route. The response and core audit recorded 262,144 total tokens.
The request took 206.25 seconds on Titus and 207.22 on alesha-pro. The longest graded coding
prompt was 17,252 tokens.

The runner used two approved core restarts, restored the baseline configuration byte for byte,
and verified Fish and ComfyUI ready in content mode. Hibana NVFP4 is the configured text recipe.
