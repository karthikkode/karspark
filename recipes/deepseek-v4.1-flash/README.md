# DeepSeek V4.1 Flash 1214

Core r53 defaults to coding mode on cold boot and after 30 idle minutes in content mode.
Queued media can switch to content after the text hold expires.

Candidate for dedicated coding mode. The installed r52 still serves Qwen. Use the stable
`text` alias through core on port 8080 with coding access. Check `GET /v1/models` before
using the explicit model name. No verified DeepSeek load, latency or memory results yet.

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
uses a headless box and a display memory daemon with DSpark. This candidate keeps native vision,
disables drafts to reclaim memory, and uses no extra daemon, socket or key. Keep the memory
guard enabled. The published speeds and fit of the original profile do not establish ours.

Follow the [release procedure](../../docs/standard.md#release-procedure) and
[engine notes](../../engines/tensorfold-mia/README.md). Finish all downloads before switching.
First load verifies and packs the Engram shards and generates kernels. Record boot time and minimum
available memory. Test tool calls, JSON, images, streaming, four simultaneous requests and retrieval
near the context boundary through core. Verify return to content. Keep Qwen registered for rollback.
