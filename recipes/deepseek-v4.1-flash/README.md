# DeepSeek V4.1 Flash 1214

Core r53 defaults to coding mode on cold boot and after 30 idle minutes in content mode.
Queued media can switch to content after the text hold expires.

Deployed for validation on edgexpert-bd12 on 2026-12-22. Use the stable
`text` alias through core on port 8080 with coding access. Check `GET /v1/models` before
using the explicit model name.

| Recipe | Model | Port | Admission | Context | Slots |
|---|---|---|---|---|---|
| `deepseek-v4.1-flash:tensorfold-mia` | `deepseek-v4.1-flash` | 10024 loopback | 115 GiB | 1,048,576 shared | 4 |

## Weights

The model and two original FP8 Engram shards total about 319.65 GB of downloads.
Run each command once from the checkout. The Spark helper serializes and retries transfers.
Check the fetch logs and both HF_REVISION markers before release. Never start another
download over a running fetch. Allow at least 600 GiB of free disk for the sources,
packed tables (~203 GB more), runtime assets and build caches.

```sh
scripts/fetch-model.sh Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark 79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0 llm/deepseek-v4.1-flash-mia
scripts/fetch-model.sh deepseek-ai/DeepSeek-V4.1-Flash-1214 1589ebaad349c28fa53ee02584ff0b48c1728522 llm/deepseek-v4.1-flash-engram config.json model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors
```

## Limits and verification

The KV pool is shared by all four streams. A single request can occupy the whole pool.
Reserve space for the answer and reasoning. TensorFold defaults to 131,072 output tokens.
Use Chat Completions or Anthropic Messages. Core health checks use the engine's model list.
With Core r54, HTTP streams have 30 minutes to get a slot and 30 minutes between pieces of model output.
Disconnecting closes the upstream request and returns the slot to the queue.

[Mia's original recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/tree/b08c3201e943558f85cfce5b90d933b53051b542)
uses a headless box and a display memory daemon with DSpark. This candidate enables DSpark and native
vision without the display daemon, socket or key. It uses the bundled MTP weights and a fresh
`r1-dspark` kernel, session and preparation cache. Only the input weights and packed Engram
tables are shared with the non-draft profile. The first load rebuilds draft-specific kernels.
Revert this recipe change through the release procedure to restore the original caches. Keep the memory
guard enabled. The published speeds and fit of the original profile do not establish ours.

Follow the [release procedure](../../docs/standard.md#release-procedure) and
[engine notes](../../engines/tensorfold-mia/README.md). Finish all downloads before switching.
First load verifies and packs the Engram shards and generates kernels. Record boot time and minimum
available memory. Test tool calls, JSON, images, streaming, four simultaneous requests and retrieval
near the context boundary through core. Verify return to content. Keep Qwen registered for rollback.

## Spark observations on 2026-12-22

With drafts disabled, core r53 and TensorFold 1214-r1 passed the live release audit at `2e01331`.
Initial engine readiness took 1,689.7 s including packing and kernel preparation.
Both Engram checksums passed and the packer read back 200,004 sampled rows with no differences.
The packed tables (189 GiB), prepared weights (105 GiB) and kernel assets persist across mode switches.
TensorFold reported 362.1 s for its first server load and 7.63 GiB available at boot completion.
Cached restart latency remains unmeasured.

With thinking disabled, four concurrent coding prompts produced 128 tokens each in 7.87 s wall time
(about 65 tokens/s aggregate through core, including client overhead). This checks concurrency,
not code accuracy. Pi successfully read the mode configuration through a workspace tool.

A synthetic uncached request through the text alias carried 1,048,348 prompt tokens
and returned the correct code placed at the start in 889.2 s. Repeated filler tested
capacity and single-key retrieval only. It occupied the full shared pool. Available memory
was about 7.8 GiB at completion. A subsequent Pi workspace read with thinking off,
JSON extraction, and identifying a blue test image via Chat Completions all passed.
The machine was left in text mode. A round trip back through content was not tested.

## DSpark benchmark on edgexpert-bd12

Deployed `1af906e` through core r53 on December 22, 2026, using TensorFold 1214-r1,
no spark-attic, native vision and a shared 1,048,576-token KV pool. First readiness
took 1,019.3 seconds with the packed Engram tables already present and new kernel and
prepared-weight caches. The server itself reported a 361.1-second load inside that interval.
Subsequent startup time has not been measured.

| Throughput in tokens/s | Drafts off | DSpark | Change |
|---|---:|---:|---:|
| Coding, single request | 28.6 | 55.5 | +94% |
| JSON generation, single request | 28.9 | 52.7 | +82% |
| Reasoning on writing prompts | 25.5 | 32.1 | +26% |
| Four concurrent coding requests, combined wall time | 62.7 | 94.7 | +51% |

[Per-request measurements and prompts](bench/dspark/measurements.json) compare the same
model and inputs through core Chat Completions. Single-request numbers are the median
of three TensorFold decode rates per category. Each request used 256 output tokens, top_k 20,
and zero cached prompt tokens. Writing prompts used thinking and temperature 1. The cap was
spent reasoning, so these numbers do not measure completed essays. Other requests used
temperature 0 with thinking off. The four-request batch generated 512 tokens total
(128 each) in 8.161 vs 5.409 seconds including SSH and HTTP overhead. The first 12 hex
characters of the SHA-256 of visible content matched in all ten deterministic pairs.
This is a short throughput comparison, not a general quality evaluation.

The synthetic 1,048,348-token prompt retrieved the correct initial code again in 891.9 s
(889.2 s baseline). It occupied the whole pool. Four concurrent short requests were tested
separately. JSON extraction, a required tool call with the exact order ID, identifying a green
test image and a Pi workspace tool read all passed.

**Memory is tight.** Boot finished with 3.65 GiB available. TensorFold predicted a 2.65 GiB
worst case, below the 3.5 GiB target. The minimum of 137 samples during the long prompt
was 3.339 GiB and the hottest sampled thermal zone reached 92.4 °C. Keep the guard enabled.
Avoid competing workloads and large transfers. Simultaneous near-full context and
multi-image input remain unverified. For rollback, revert the configuration change
in `1af906e` through the standard release procedure and preserve both caches.
