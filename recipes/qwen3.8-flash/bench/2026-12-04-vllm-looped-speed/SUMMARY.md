# Flash-Next loop and residual-vector speed trial on Spark

The trial compares the configured Hibana NVFP4 text recipe with vLLM serving the installed
RadixArk NVFP4 checkpoint, the trained two-pass loop, and the same 43 residual vectors at scale 1.
The vLLM recipes use one active text slot, FP8 KV, NVMe-backed PLE, and a 262,144-token window.
The graph-only arm changes the earlier eager recipe to full decode CUDA graph replay. The MTP arm
adds three proposals per verification round, native Qwen MTP weights, and standard rejection
sampling. Its r2 image also skips a redundant multiply when the vector scale is exactly one.

The [coding harness](../../../../bench/flash-next/CODING.md) submitted the same three streaming
requests through karspark-core using `xhigh` reasoning, temperature 0.7, top-p 0.9, top-k 20,
seed 42, and a 6,144-token output cap. The grader ran 25 functional checks. Decode rates count
reasoning tokens and use the time between the first and last generated chunks. The smoke-test
rates below instead divide completion tokens by the full request time.

## Effect of decode CUDA graphs

| Same interval-merger smoke request | Completion tokens | Reasoning tokens | Wall seconds | Tokens per wall second |
|---|---:|---:|---:|---:|
| [Eager vLLM](../2026-12-04-vllm-looped/SUMMARY.md) | 637 | 517 | 48.88 | 13.03 |
| vLLM with decode graphs | 637 | 517 | 43.19 | 14.75 |
| vLLM with decode graphs and MTP | 489 | 361 | 20.84 | 23.47 |

vLLM recorded `FULL` graph replay for one-token decode steps and sustained about 14.7–14.9
tokens/sec during the smoke request. The 11.6% wall-time reduction leaves most of the gap to
Hibana, which uses specialized kernels and a distilled MTP draft. Looping visits 16 layers again
and maintains independent attention and recurrent state for that pass.
The vector path runs 59 projections per full target forward and materializes the deferred hidden
state at those points. Disk PLE row staging also runs before the graph. This trial isolates the
graph change on the same engine. The individual costs of those other differences were unmeasured.

The MTP arm confirmed `FULL` graph replay for four-token target verification. It matched the
graph-only arm's answers byte for byte on two short greedy prompts. Sampled output changed with
speculation enabled, including on the interval-merger prompt. vLLM logged that the QSA indexer
rebuilds draft attention metadata eagerly because it cannot update that metadata in place.

## Matched coding tasks

| Recipe | Median decode tok/s | Slowest–fastest tok/s | Completion tokens | Total wall seconds | Checks |
|---|---:|---:|---:|---:|---:|
| Hibana NVFP4 | 91.60 | 90.56–92.90 | 11,436 | 131.78 | 25/25 |
| vLLM with decode graphs | 14.72 | 14.67–14.79 | 7,192 | 503.74 | 25/25 |
| vLLM with decode graphs and MTP | 21.87 | 21.57–22.29 | 4,870 | 240.26 | 25/25 |

| Task | Input tokens | Hibana tokens / wall seconds | Graph tokens / wall seconds | MTP tokens / wall seconds |
|---|---:|---:|---:|---:|
| Rolling activity | 194 | 2,148 / 23.50 | 675 / 46.03 | 591 / 27.55 |
| Free intervals | 294 | 4,510 / 49.62 | 3,157 / 214.95 | 1,505 / 71.12 |
| Ordered dispatch | 17,252 | 4,778 / 58.67 | 3,360 / 242.76 | 2,774 / 141.58 |

The graph recipe used 37.1% fewer completion tokens and took 3.82 times as long to finish.
The MTP recipe used 57.4% fewer completion tokens and took 1.82 times as long to finish as Hibana.
All three recipes returned passing code on all three tasks. The token counts and functional
checks cover one sampled run per task and recipe. Hibana uses a different target precision and
its own distilled MTP draft with relaxed acceptance. Its client and engine decode measurements
match at one decimal place. Its ordered-dispatch request reused 64 cached input tokens. Both
vLLM candidates have prefix caching disabled. These are single-stream runs.

Across the five smoke requests and the three coding requests, vLLM accepted 3,403 of 6,504
draft tokens (52.3%) in 2,168 verification rounds. Its metric reports 2.57 tokens per round
including the target token. At that acceptance, 100 tokens/sec would require about 26 ms per
round. The steady 14.7 tokens/sec with one token per graph-only step corresponds to 68 ms per
step. The main remaining work is to reduce target execution cost alongside draft overhead.

## Context boundary

Both recipes processed the same 262,143 raw prompt IDs through core's Completions endpoint
and generated one token. The graph-only arm took 206.42 seconds and the MTP arm took 207.22.
The responses and core audit recorded 262,144 total tokens for each. Both startup logs recorded
two passes, 210 attached LoRAs, and 43 loaded vectors. The longest graded coding prompt
in this trial was 17,252 tokens.

## Restoration

The runner used three approved karspark-core restarts and restored the baseline configuration
byte for byte. Content mode returned with Fish and ComfyUI ready. Hibana NVFP4 is the configured
text recipe. Both loop speed recipes are experimental.
