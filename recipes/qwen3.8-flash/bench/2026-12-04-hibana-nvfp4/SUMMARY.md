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
| Hibana NVFP4 hybrid | 95.3 | 93.7 | 102.8 | 1/3 | 3/3 | 25/25 |

The client calculated decode throughput from completion-token usage between the first and last
generated chunks. Completion tokens include reasoning. All six Hibana client samples matched the
native engine records on exact input/output counts and request timing. Rounded native rates were
107.4, 116.4, and 110.2 tok/s for W3 and 95.3, 102.9, and 93.8 tok/s for the hybrid. Two Salient
requests reached the output cap during reasoning and returned no code.

| Task | Prompt tokens | Salient decode / wall s | W3 decode / wall s | Hybrid decode / wall s |
|---|---:|---:|---:|---:|
| Rolling activity | 194 | 44.1 / 79.5 | 107.4 / 41.9 | 95.3 / 17.3 |
| Free intervals | 294 | 45.2 / 136.8 | 116.4 / 39.7 | 102.8 / 44.0 |
| Ordered dispatch | 17,252 | 43.1 / 150.6 | 110.2 / 50.7 | 93.7 / 58.6 |

The hybrid finished the three requests in 120.0 seconds of summed wall time with 11,069 completion
tokens. W3 took 132.2 seconds with 13,645 tokens. The hybrid used 1,619 tokens on the rolling-activity
task against W3's 4,307. W3 finished the other two tasks sooner. These are three observed requests per
recipe, including one with a 17K-token prompt. Both Hibana profiles ran at concurrency one for the test.

The NVFP4 hybrid loaded the model and selected the 64K, one-slot profile. Both startup attempts
in the first trial stopped after the host-memory guard tripped while compiling FlashInfer's expert
kernel. The runner restored the original configuration and content mode. The same image then
completed a CPU-only kernel build into the persistent FlashInfer cache. The approved hybrid-only
retry reached readiness in 59.0 seconds, with 101.0 GiB whole-box memory used at the ready snapshot.
The final hybrid status snapshot showed 102.9 GiB used. The three request hashes on retry matched the
earlier Salient and W3 requests.

After the retry, the runner restored the byte-for-byte baseline and verified both content engines
ready. Salient is the configured text default.
