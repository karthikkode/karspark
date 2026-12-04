# Short xhigh coding benchmark

This is a single-client comparison through karspark-core. Three requests cover an event window, an interval-merging bug, and dependency scheduling with a longer diagnostic journal. Each recipe receives the same request bodies using the `text` alias, `xhigh` reasoning, seed 42, temperature 0.7, top-p 0.9, top-k 20, and a 6,144-token cap. The wrapper expects the recipe to be ready in text mode and runs on the existing `karspark/bench:4` image.

```bash
bench/flash-next/run-coding.sh spark qwen3.8-flash:vllm-salient /absolute/path/salient-coding.json
bench/flash-next/run-coding.sh spark qwen3.8-flash:hibana-fast /absolute/path/hibana-coding.json

python3 bench/flash-next/coding.py grade /absolute/path/salient-coding.json --out /absolute/path/salient-graded.json
python3 bench/flash-next/coding.py grade /absolute/path/hibana-coding.json --out /absolute/path/hibana-graded.json
python3 bench/flash-next/coding.py compare /absolute/path/salient-graded.json /absolute/path/hibana-graded.json \
  --out /absolute/path/coding-comparison.json
```

The trial runner can pass `run-coding.sh` an output directory with `KARSPARK_BENCH_HOST` and `KARSPARK_BENCH_RECIPE_ID`. To compare both Hibana variants with Salient, prepare a bundle for `hibana-fast hibana-nvfp4` and pass `run-coding.sh` to the runner. Source hashes and request-body hashes check that outputs came from the same suite. Choose fresh result paths and use the same `--max-tokens` and `--timeout` for each run.

Generation saves the raw responses, token usage, finish reason, first and last generated-chunk timestamps, and request wall time. Report decode separately from wall throughput. Decode includes streamed reasoning tokens in the completion count. The comparison reports each case and summarizes both all measured rows and rows with at least 512 generated tokens. Three prompts establish the observed range for this suite.

The grader uses the local Docker daemon and requires the pinned Python image declared in `coding.py`. It sends one generated module per network-disabled container with a read-only filesystem, no mounts or credentials, and bounded CPU, memory and output. The host process holds expected answers and scores the returned outcomes, including input mutation. The offline command below checks the request settings, source extraction and scoring without contacting core or Docker.

```bash
python3 bench/flash-next/coding.py self-check
```
