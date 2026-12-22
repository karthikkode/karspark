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
