# Flash Next bake-off

Both recipes receive the same inputs through karspark-core’s `text` alias. Run against one ready recipe at a time with an idle gateway. The runner checks the active mode and recipe through `/v1/status` before each group. Deploy each selection through the standard release process before benchmarking. [Trial procedure](../../recipes/qwen3.8-flash/README.md)

The [short coding benchmark](CODING.md) runs three max-effort coding tasks through the same text route and grades the implementations with unit tests.
The [long-context benchmark](LONG-CONTEXT.md) measures exact context, cold and cached prompts, and concurrent decode.

```bash
bench/flash-next/run.sh spark qwen3.8-flash:vllm-salient /absolute/path/vllm-salient.json
bench/flash-next/run.sh spark qwen3.8-flash:hibana-fast /absolute/path/hibana-fast.json
python3 bench/flash-next/bakeoff.py compare /absolute/path/vllm-salient.json /absolute/path/hibana-fast.json \
  --out /absolute/path/comparison.json
```

With `KARSPARK_BENCH_HOST` and `KARSPARK_BENCH_RECIPE_ID` set in the environment, pass `run.sh` a local output directory. The result filename is the recipe ID with its colon replaced by a dash. Both forms accept `--runs N`, `--long-records N`, and `--timeout N`. The defaults are two trials, 2,200 synthetic records per long prompt, and 300 seconds per request. Use the same settings and harness revision for both recipes. Use fresh output paths for reruns.

The wrapper runs the existing `karspark/bench:4` image with a read-only harness mount. It sends requests to core on `127.0.0.1:8080` and supplies the owner key from `~/core/env` inside the remote shell. Only the benchmark files and results are staged in a private scratch directory. Raw results are copied back even when a completed run reports a request failure.

## What the results measure

- **Speed** uses four distinct prose and code prompts with one or four clients, at temperatures 0 and 1. Thinking is off for this lane. Requests send an explicit seed of 42, `top_p=1`, `top_k=-1`, and a 512-token output cap. The harness records gateway TTFT, wall time, usage and finish reason. Decode rates are estimates from the first to last generated chunk and usage token counts. Wall throughput includes initial prefill, gateway time and response completion. Concurrent batch throughput uses one elapsed span for the entire wave. An engine may implement the same sampling parameters differently.
- **Quality** checks strict schema output, reasoning on a fixed Python trace, and a two-turn tool interaction with typed arguments and a scripted response. It scores exact retrieval from a unique long prompt and short answers while a second long prompt is decoding. The overlap check records whether at least one short stream emitted output during the long stream’s decode span. Inspect the raw timing before interpreting a missed overlap. The harness reads generated code and tool calls as data.
- **Evidence** includes each merged stream, both tool turns when available, exact checks, token counts, timings, status snapshots, harness hashes, and prompt hashes for single-turn cases. Results are saved after every group. A preflight or speed transport failure returns nonzero. Quality misses remain in the comparison so both recipes can be measured. Compare both task success and latency before choosing a recipe.
