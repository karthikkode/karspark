# Hibana FP32 recurrent state on one Spark, December 4, 2026

The INT8 and FP32 recipes ran the same `karspark/hibana-nvfp4:1.4.0-r2` image, NVFP4 routed
weights, FP8 KV cache, eight-slot setting, and 262,144-token context through karspark-core. The
candidate set `HIBANA_SSM_STATE=fp32`. The engine reported Triton prefill with INT8 state and CuTe
prefill with FP32 state. The pools measured 655,047 KV pages and 96 state slots with INT8, and 467,870
KV pages and 70 state slots with FP32. The state pool grew from 4.39 to 7.54 GiB.

INT8 ran first. A/B request hashes matched for every wave and the context boundary probe. The
streamed requests used `xhigh` reasoning, temperature 0.7, top-p 0.9, top-k 20, seed 42, and a
2,048-token output cap. All 20 requests matched native engine records. The three solo prompts
rendered to 236,087, 236,258, and 236,100 tokens. The first two had zero cached tokens, and the third
reused 64 tokens on each arm. Concurrent waves reused 0–64 tokens per request on each arm.

## First token and decode at 236K

| Per-request metric | INT8 | FP32 |
|---|---:|---:|
| First token, median (range) | 83.50 s (83.50–84.00 s) | 76.86 s (76.67–77.04 s) |
| First visible answer token, median | 96.86 s | 90.99 s |
| Decode tok/s, median (range) | 102.66 (98.99–107.40) | 100.76 (94.89–102.98) |
| Complete response, median | 97.31 s | 91.49 s |

The median time to first token fell by 6.64 seconds (7.9%). Client decode rates include reasoning
tokens and use first-to-last output chunk timing. Native prefill medians were 83.13 and 76.51 seconds.

## Quality

Each arm passed all nine early, middle, and late retrieval checks and all 60 functional Python
checks across the three solo policy prompts. Both requests in each two-request wave passed.
INT8 passed all four half-window responses, and FP32 passed three. The FP32 miss returned a wrong
approval value and embedded it in otherwise correctly shaped code. All chat requests stopped naturally.
The small synthetic suite and fixed arm order limit conclusions about general coding quality and
performance across boots.

## Concurrency

| Fresh requests | State | Peak admitted / generating | Peak queued | First-token range | Median decode tok/s per request | Wave wall time | Combined wall tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 × ~236K | INT8 | 2 / 2 | 0 | 109.5–182.0 s | 46.6 | 187.0 s | 3.97 |
| 2 × ~236K | FP32 | 1 / 1 | 1 | 77.1–156.3 s | 104.3 | 158.9 s | 3.48 |
| 4 × ~131K | INT8 | 4 / 4 | 0 | 108.3–191.4 s | 10.8 | 197.6 s | 6.83 |
| 4 × ~131K | FP32 | 3 / 3 | 1 | 67.4–178.5 s | 5.6 | 183.7 s | 7.46 |

The engine sampled admission, queued requests, and peak generating requests once per second. Both
waves finished in both arms. The FP32 two-request wave ran serially and finished sooner with
shorter generated responses. Per-request decode includes pauses while other prompts prefill.
Combined wall speed includes queue time and prefill. Neither arm recorded KV retractions or
host-memory admission holds in these waves.

## Full 262K window

Both recipes accepted exactly 262,143 input tokens and generated one token through core’s
Completions endpoint. Both probes had zero cache hits. The full request took 103.03 seconds on
INT8 and 106.53 seconds on FP32. This probe used matched raw token IDs and a one-token output cap.

The trial restored the original INT8 text default and returned the Spark to its previous content
mode. Fish and ComfyUI reached ready. The comparison used two core restarts and the installed
weights.
