# Salient and Hibana on Spark, 2026-12-03

Hibana was the faster backend on all four matched speed workloads. Salient remains the normal text-mode
recipe. Hibana lacks `/v1/responses` and showed a regression on sampled technical prose.

## Speed through core

| Setting | Metric | Salient | Hibana | Hibana / Salient |
|---|---|---:|---:|---:|
| Temperature 0, one client | Decode tok/s | 58.4 | 147.3 | 2.52× |
| Temperature 1, one client | Decode tok/s | 52.1 | 108.0 | 2.07× |
| Temperature 0, four clients | Total wall tok/s | 95.0 | 241.8 | 2.55× |
| Temperature 1, four clients | Total wall tok/s | 82.1 | 176.5 | 2.15× |

Single-client median TTFT was 0.232 s for Salient and 0.130 s for Hibana at temperature 0, and 0.222 s
and 0.128 s at temperature 1. Median standalone long-context TTFT was 50.00 s and 36.48 s, respectively,
on about 109K input tokens. The four-client aggregate divides tokens by the elapsed wall time for the
whole wave. Single-client decode is estimated from the first to last generated chunk.

The recipes ran sequentially through `model: text` on `/v1/chat/completions`. Both received the same four
speed prompts with thinking off, seed 42, `top_p=1`, `top_k=-1`, and a 512-token speed limit. There were
three repetitions, 48 speed requests per engine and zero stream errors or missing token usage. Both
engines hit the output cap on every code speed prompt. These timed outputs are partial code samples.

## Quality

- Both engines passed 27/27 output checks and 3/3 mixed-context overlap checks. The suite covered JSON
  schema, a Python code trace, typed tool arguments with a tool follow-up, and exact retrieval at about
  109K input tokens. All nine short answers per engine were correct during the three mixed-context batches.
- At temperature 1 with unrestricted sampling, both engines produced incoherent prose. In the three
  single-client technical-prose runs, Hibana lost coherence before the end each time. Salient's three
  corresponding samples stayed coherent up to the output cap. Hibana returned three visibly incoherent
  samples with an early `stop` across the temperature-1 speed lane, compared with one for Salient.

## Startup and evidence

Salient took 288.0 s to reach readiness. Hibana r3 took 339.6 s on a fresh kernel cache. Hibana logged 38 s
for loading its weights before CUDA compilation, graph capture, and warmup. Harness status samples
reached 105.1 GiB used for Salient and 107.2 GiB for Hibana. Hibana's highest sampled GPU temperature
was 83°C. Samples are taken at benchmark boundaries and can miss short peaks.

After the trial, core stopped Hibana and restored the original config byte-for-byte. Salient is the
configured text engine and the prior `content` mode is active with Fish and ComfyUI ready.

[Comparison JSON](comparison.json) · [Salient raw results](qwen3.8-flash-vllm-salient.json) ·
[Hibana raw results](qwen3.8-flash-hibana-fast.json) · [Engine observations](observations.jsonl) ·
[Hibana startup trace](hibana-startup.txt)
