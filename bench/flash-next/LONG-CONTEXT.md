# Flash-Next long-context benchmark

The harness sends matched requests to the `text` alias through karspark-core. The Spark wrapper
uses the existing `karspark/bench:4` image and the core owner key from the Spark key store. Each
launch expects its named recipe to be ready in text mode and keeps the ready epoch in the result.
Use a fresh tag for separate trials and the same tag for both arms of a matched comparison.

Run a single semantic probe near the context ceiling and an exact capacity check first.

```bash
bench/flash-next/run-long-context.sh spark-lan qwen3.8-flash:hibana-nvfp4 /tmp/context-capacity.json \
  --probe-cells 260000x1 --exact-boundary --tag ctx-capacity-a
```

The semantic probe asks for two approval values about 5% and 95% of the way through a synthetic
archive with thinking disabled and greedy decoding. It requires both values and a natural stop.
The exact check submits 262,143 ordinary
token IDs as a completion prompt and requests one token. It verifies the input, output and total
usage counts, finish reason and nonempty output, and reports wall time without a token rate.
The exact check measures the configured window independently of chat template overhead.

Run separate files for the initial measurements and additional capacity probes if they need to
fit different benchmark windows.

```bash
bench/flash-next/run-long-context.sh spark-lan qwen3.8-flash:hibana-nvfp4 /tmp/context-main.json \
  --cells 131072x1,131072x2,131072x4,235930x1,235930x2 \
  --warm-cells 131072x4,235930x2 --tag ctx-main-a

bench/flash-next/run-long-context.sh spark-lan qwen3.8-flash:hibana-nvfp4 /tmp/context-capacity-burst.json \
  --cells 131072x5,235930x3,32768x8 --tag ctx-capacity-burst-a
```

Each cell is `prompt_tokensxclients`. The defaults are one client at 131,072 and 235,930 tokens
with a 262,144-token context denominator. `--levels` and `--targets` form a Cartesian grid as an
alternative to `--cells`. `--runs` repeats the selected cells. The trial runner may set
`KARSPARK_BENCH_HOST` and `KARSPARK_BENCH_RECIPE_ID` and pass a new local output directory as
the wrapper's first argument.

For a recurrent-state trial, use the same fresh tag and flags in both arms.

```bash
bench/flash-next/run-long-context.sh "$result_dir" \
  --cells 235930x1,235930x2,131072x4 --solo-repeats 3 --policy-coding \
  --max-tokens 2048 --exact-boundary --tag fp32-paired-a
```

`--solo-repeats` runs independent solo samples while measuring concurrent waves and the exact
boundary once per `--runs` repetition. `--policy-coding` uses solo prompts with three exact keys
about 5%, 50% and 95% through the archive. The model must retrieve the values and apply them in a
Python access-control function. The grader compiles only a validated return expression with
primitive inputs and no builtins, and checks its behavior on ordinary, override and boundary
cases. The raw result reports retrieval and functional scores separately. All chat waves use
`xhigh`. The 2,048-token cap gives policy prompts more room to reason and complete their code.

Prompt sizes use an estimate of 49.65 tokens per archive record. The raw result keeps the actual
engine usage and the fixture's record count, byte count and hashes. If the actual count misses a
target, estimate a revised `--fixture-density` as `(actual_prompt_tokens - 180) / records` from
a representative cold request. Allow headroom for the output cap and chat template, especially
near the ceiling. The c4/c5 or c2/c3 cells can take several minutes if long prefills run in
sequence. `--timeout` controls the client deadline in seconds and defaults to 900.

## Reading results

- Independent cold requests have distinct archive prefixes. Each warm follow-up repeats its
  preceding conversation, including the original user message and model reply, and appends a new
  lookup. Inspect the actual cached tokens and cache fractions. A missing count is null. Editing a
  large user message can reprefill it even when most of the text is identical.
- The speed waves enable `xhigh` reasoning with a 512-token output cap by default. The coding
  fixture requires a JSON approval and a single Python equality function validated with an AST.
  The harness never executes generated code. Scoring records marker and code validity separately
  from the natural stop, so a length stop is visible.
- Core audit metadata gives slot queue time. Wall, first and last output, and aggregate rates use
  the client clock. The client's wall rate covers queue, prefill and generation. Client decode
  uses first to last generated chunks, can include scheduling gaps and can be absent for a
  single chunk. Peak overlapping decode streams and all-stream overlap seconds show how much
  concurrent decoding was observed. A cold wave can admit multiple requests while still
  delivering their output sequentially.
- The result preserves each completed wave, including failures. A completed matrix means its
  requests were attempted. Interpret capacity using errors, timeouts, actual context and cache
  counts, finish reasons and overlap together.

Native Hibana logs can be correlated offline. Provide Docker log output scoped to this benchmark
and its engine. The join matches exact route and token counts within the client time interval on
the Spark, checking cached usage when available and leaving ambiguous matches unassigned.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 bench/flash-next/long-context.py self-check
PYTHONDONTWRITEBYTECODE=1 python3 bench/flash-next/long-context.py correlate /tmp/context-main.json \
  --engine-log /tmp/hibana-scoped.jsonl --out /tmp/context-main-joined.json
PYTHONDONTWRITEBYTECODE=1 python3 bench/flash-next/long-context.py compare /tmp/baseline.json /tmp/candidate.json \
  --out /tmp/context-comparison.json
```
