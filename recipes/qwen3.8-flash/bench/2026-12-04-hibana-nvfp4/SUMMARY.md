# Flash-Next max-effort coding on Spark, 2026-12-04

Each arm received the same three Python tasks through core's `text` alias as a single active client.
The prompts covered an event window, interval merging, and dependency scheduling with a long
diagnostic journal. Prompt counts were 194, 294, and 17,252 tokens. Requests enabled `xhigh` reasoning,
temperature 0.7, top-p 0.9, top-k 20, seed 42, and a 6,144-token output cap. The offline grader used
25 unit checks across the three implementations. See the [coding benchmark](../../../../bench/flash-next/CODING.md).

| Recipe | Median decode tok/s | Slowest | Fastest | Requests at 100+ | Tasks passed | Unit checks |
|---|---:|---:|---:|---:|---:|---:|
| Salient NVFP4 | 44.1 | 43.1 | 45.2 | 0/3 | 1/3 | 7/25 |
| Hibana W3 | 110.2 | 107.4 | 116.4 | 3/3 | 3/3 | 25/25 |

The client calculated decode throughput from completion-token usage between the first and last
generated chunks. Completion tokens include reasoning. The three W3 client samples matched the
native engine records on exact input/output counts and request timing. The native rates were
107.4, 116.4, and 110.2 tok/s. The W3 request rates including prompt processing were 102.9, 113.6,
and 95.4 tok/s. Two Salient requests reached the output cap during reasoning and returned no code.

The NVFP4 hybrid loaded the model and selected the 64K, one-slot profile. Both startup attempts
stopped after the host-memory guard tripped while compiling FlashInfer's expert kernel. No timing
requests reached the hybrid. The runner verified the original configuration digest and returned to
ready content mode with Salient selected for text. The same image then completed a CPU-only build of
the NVFP4 expert kernel into the persistent FlashInfer cache. A post-prewarm hybrid trial is pending.
