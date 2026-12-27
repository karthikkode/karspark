# Mistral 5 Nano

`mistral-5-nano:alzeo` is the validation candidate for GIOS research on one Spark.

| Mode | Model | Host port | Admission | Request window | Slots |
|---|---|---|---|---|---|
| `kardata` (default) | `mistral-5-nano` | 10025 loopback | 110 GiB | 131,072 tokens | 16 |

Core keeps 16 request slots and vLLM accepts up to 16 active sequences. The 128K window includes input, reasoning and output. All requests share the KV cache, so sustained concurrency depends on prompt length and cache use.

Alzeo uses Mistral's released MXFP4 weights, three-token MTP with target verification, FP8 KV cache, prefix caching and chunked prefill. This profile uses 74% vLLM memory utilization. The 110 GiB reservation and container cap leave room for allocations outside the cache. Actual resident and peak memory on this Spark still need measurement.

## Weights

The Spark fetched `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` on December 27, 2026. All eight files passed the [pinned checksum manifest](weights.sha256). The checkpoint is about 63.3 GB.

```sh
scripts/fetch-model.sh mistralai/NemoChonk-Nano-95B-A7B-Preview 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 llm/mistral-5-nano LICENSE.md 'consolidated-*.safetensors' consolidated.safetensors.index.json params.json tekken.json
```

## Validation

Follow the [release procedure](../../docs/standard.md#release-procedure) and get owner approval before deploying or selecting Kardata mode. Then check `GET /v1/models` through core. When Nano shows as loaded, use `model: mistral-5-nano` with an owner or coding-authorised key. The owner selects when to leave Kardata for `text` or `content`.

Send `reasoning_effort: max` to `POST /v1/chat/completions` for the initial quality trial. Core forwards the setting to Nano on this endpoint.

Measure cold and warm start, available host memory, preemptions and latency while running real GIOS requests at 16-way concurrency. Verify tool calls, citation support, company identity and valid structured responses through core. Treat the [upstream GB10 measurements](https://github.com/hasso5703/alzeo/blob/v1.70.0/docs/mistral-5-nano-evidence.md) as a reference until the local trial has results.
