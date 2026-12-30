# Mistral 5 Nano

`mistral-5-nano:alzeo` is the validation candidate for GIOS research on one Spark.

| Mode | Model | Host port | Admission | Request window | Slots |
|---|---|---|---|---|---|
| `kardata` (default) | `mistral-5-nano` | 10025 loopback | 110 GiB | 1,048,576 tokens | 32 |

Core has 32 request slots and vLLM accepts up to 32 active sequences. The 1,048,576-token window includes input, reasoning and output. Requests draw from one shared KV cache as they grow. Long requests can fill the cache before all 32 slots are in use. The Spark reported 3,033,331 cache tokens after the 1M release.

Alzeo uses Mistral's released MXFP4 weights, three-token MTP with target verification, FP8 KV cache, prefix caching and chunked prefill. This profile uses 74% vLLM memory utilization. The 110 GiB reservation and container cap leave room for allocations outside the cache. Actual resident and peak memory on this Spark still need measurement.

## Weights

The Spark fetched `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` on December 27, 2026. All eight files passed the [pinned checksum manifest](weights.sha256). The checkpoint is about 63.3 GB.

```sh
scripts/fetch-model.sh mistralai/NemoChonk-Nano-95B-A7B-Preview 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 llm/mistral-5-nano LICENSE.md 'consolidated-*.safetensors' consolidated.safetensors.index.json params.json tekken.json
```

## Validation

Follow the [release procedure](../../docs/standard.md#release-procedure) and get owner approval before deploying or selecting Kardata mode. Then check `GET /v1/models` through core. When Nano shows as loaded, use `model: mistral-5-nano` with an owner or coding-authorised key. The owner selects when to leave Kardata for `text` or `content`.

Send `reasoning_effort: max` to `POST /v1/chat/completions` for the initial quality trial. Core forwards the setting to Nano on this endpoint.

Measure cold and warm start, available host memory, preemptions and latency with real GIOS requests at 16 and 32 workers. Verify tool calls, citation support, company identity and valid structured responses through core. Alzeo reported 325.5 output tokens per second for a burst of 32 short requests on one GB10. The [upstream measurements](https://github.com/hasso5703/alzeo/blob/v1.70.0/docs/mistral-5-nano-evidence.md) give the test conditions.

### Spark observations on December 27, 2026

Core r55 deployed commit `587f7a7` for validation. Alzeo reported a shared KV cache of 2,774,357 tokens. That is roughly 87K tokens per active request if 32 requests share it evenly. The per-request limit is 131,072 tokens, including output.

Core admitted 32 concurrent short arithmetic requests. All 32 returned the correct answer in 8.5 seconds for the batch. The lowest sampled host memory available during the test was 29.35 GiB. Sustained GIOS throughput and long-context concurrency still need measurement.

### Spark observations on December 30, 2026

Core r55 deployed commit `9fdb647` for validation. The engine logged 3,033,331 shared KV cache tokens in 22.54 GiB of cache memory and a 1,048,576-token window. The immediately preceding 128K process reported 2,845,642 cache tokens. Both profiles used 74% GPU memory utilization and 32 request slots.

Two concurrent streaming requests through Core returned the correct markers from inputs of 145,034 and 100,034 tokens. They completed in 92.7 and 93.4 seconds, respectively. vLLM logged both requests running with 8.9% shared cache usage during the test.
