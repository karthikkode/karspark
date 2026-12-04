# qwen3.8-flash (the text-mode model)

| | |
|---|---|
| Model | Qwen3.8-Flash-Next: 176B MoE (125B main + 51B n-gram "PLE" table), ~6B active, 262K context, text + vision |
| Default weights | RadixArk NVFP4 routed experts with calibrated decode projections and the distilled MTP draft. See the pins below. |
| Salient baseline weights | `nvidia/Qwen3.8-Flash-Next-NVFP4` @ `fc694b54fb0174e0913e6adf86691ef85a4ead47` → `~/models/llm/qwen3.8-flash-next-nvfp4` (132.7 GB) |
| Salient baseline fetch | `scripts/fetch-model.sh nvidia/Qwen3.8-Flash-Next-NVFP4 fc694b54fb0174e0913e6adf86691ef85a4ead47 llm/qwen3.8-flash-next-nvfp4` |

## Recipes

| id | engine | memory | notes |
|---|---|---|---|
| `qwen3.8-flash:vllm-salient` (baseline, port 10011) | [vllm-salient](../../engines/vllm-salient/README.md) build 2026-10-14-77154ca6 | ~100 GiB (0.80 util, 112g cap). Runs alone | MTP up to 6 drafts with a confidence stop (3 under load), FP8 KV, prefix caching, `qwen3_xml` tools, `qwen3` reasoning, thinking **off** by default, max 6 concurrent sequences |
| `qwen3.8-flash:hibana-fast` (experimental, port 10012) | `karspark/hibana:1.4.0-r3` | 110 GiB admission budget. Runs alone | 3-bit experts, FP8 trunk, distilled MTP, four slots, 262K context. 339.6 s first load on Spark. |
| `qwen3.8-flash:hibana-nvfp4` (model **`qwen3.8-flash`**, mode `text`, port 10013) | `karspark/hibana-nvfp4:1.4.0-r2` | 115 GiB admission budget. Runs alone | NVFP4 routed experts, 3-bit trunk decode copies, distilled MTP, 262,144 tokens per request and eight slots sharing a KV pool. |
| `qwen3.8-flash:hibana-nvfp4-fp32` (experimental, port 10014) | `karspark/hibana-nvfp4:1.4.0-r2` | 115 GiB admission budget. Runs alone | Same weights and serving settings with FP32 Gated DeltaNet recurrent state. |
| `qwen3.8-flash:vllm-looped` (experimental, port 10015) | `karspark/vllm-looped:0.34.0-r1` | 115 GiB admission budget. Runs alone | RadixArk NVFP4 base with a trained two-pass loop and refusal-ablation vectors. Text only, one slot, 262,144-token target. |
| `qwen3.8-flash:vllm-looped-graph` (experimental, port 10016) | `karspark/vllm-looped:0.34.0-r1` | 115 GiB admission budget. Runs alone | Same loop and vectors with decode graph replay. |
| `qwen3.8-flash:vllm-looped-mtp` (experimental, port 10017) | `karspark/vllm-looped:0.34.0-r2` | 115 GiB admission budget. Runs alone | Two passes, vectors, decode graphs, and native MTP using standard rejection. |
| `qwen3.8-flash:vllm-looped-titus` (experimental, port 10018) | `karspark/vllm-looped:0.34.0-r2` | 115 GiB admission budget. Runs alone | Merged Titus two-pass adapter with the matched MTP and residual-vector settings. |

### Hibana weight pins

| Source | Destination under `~/models/llm/` | Size |
|---|---|---|
| `RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225242aacd3dbd3f9407468c2ee9a9d2594` | `qwen3.8-flash-next-hibana-base` | 135.2 GB |
| `yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad@5c4c62a62853caebea8cedda7fbed952efa1effe` | `qwen3.8-flash-next-hibana-w3` | 50.9 GB |
| `prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head@cd86f87746e3bd7a44404a5e12e541646cff82c5` | `qwen3.8-flash-next-hibana-draft` | 1.2 GB |

The vLLM loop trial reuses the RadixArk base and mounts two offline add-ons. The loop adapter is
`alesha-pro/Looped-Qwen3.8-Flash-Next@6dd1db3e9e66ae80e29cfc816f604cc0960e0cec` in
`qwen3.8-flash-next-loop-adapter` (281 MB). The vector pack is
`Mambavtt/qwen3.8-flash-next-refusal-ablation-vectors@7b009deb2d3f21c5bb199366cb39e3ed129b4207`
in `qwen3.8-flash-next-refusal-vectors` (419 kB). The vLLM trials disable prefix caching. The eager
and graph-only recipes also disable speculative decoding.

The Titus arm mounts `sliderforthewin/Looped-Qwen3.8-Flash-Next@e494c4da2b1461e128e3034f1a006148dbd50d9f`
at `qwen3.8-flash-next-titus-loop-adapter` (281 MB). It fetches `ckpt_final.safetensors` and
`ckpt_final.json`, reuses the same base and vectors, and uses the `vllm-looped-mtp` settings.
The Titus trial measured 22.5 tok/s median with both overlays active. It passed 25/25 coding
checks and took 283 seconds on the three tasks, versus 240 seconds for the saved alesha-pro control
with the same requests. [Titus trial](bench/2026-12-04-vllm-looped-titus/SUMMARY.md)

The `text` mode selects Hibana NVFP4. It serves OpenAI Chat Completions and Anthropic Messages. The
Salient recipe supports `/v1/responses` when selected. All engines run through core.

The NVFP4 variant reuses the same three weight mounts and kernel cache. It keeps the RadixArk routed
experts, along with Hibana's 3-bit trunk decode copies and fast draft verification. Its image includes
the NVFP4 budgeted-routing fixes. Use `scripts/build-images.sh --hibana-nvfp4-cache` before a trial to
build the image and compile FlashInfer's NVFP4 expert kernel with the model unloaded. Compiling this
kernel with the weights resident can trigger the engine's host-memory guard.

Build with `scripts/build-images.sh --hibana`. Hibana compiles the required FlashInfer kernels on first
use and reuses them from the persistent engine cache. Fetch the three pins with `scripts/fetch-model.sh`.
Run `scripts/convert-weights.sh` with the `tensors` check on both draft `.pt` files, writing
`mtp-t35-overlap-body.safetensors` and `mtp-t35-overlap-w3exp.safetensors` in the draft directory.
See the [engine README](../../engines/hibana/README.md) for the upstream patch stack and launch settings.

For an approved live benchmark, stage configs with
`scripts/hibana-trial.sh prepare <deployed-git-ref> <new-bundle-dir>`. Run
`scripts/hibana-trial.sh run <bundle-dir> spark -- bench/flash-next/run.sh <result-dir>` to benchmark
each recipe through core and restore the prior config and mode. The bundle records engine identity,
load times and resource snapshots. The [benchmark README](../../bench/flash-next/README.md) describes
the requests, grading, and raw result files.

Append one or more recipe names to `prepare` to stage experiments. The runner measures the existing
text recipe first and then each trial in order, using the same benchmark command for every arm. Use
`run-candidates` with a bundle containing only the unfinished candidate when the matched baseline
results are already available. If a run loses its controller after saving the baseline results and
before deploying a candidate, `resume-candidates` continues from the same bundle and retains the
recorded mode for restoration. It first checks that the live config still matches the baseline.

Stage `vllm-looped` with `prepare` and build it with `scripts/build-images.sh --vllm-looped spark`.
The candidate targets the same core routes as the current text mode. The trial runner restores
Hibana NVFP4 and the prior mode after the test. The [live loop trial](bench/2026-12-04-vllm-looped/SUMMARY.md)
records engine startup and the responses observed with both add-ons enabled.

Stage `vllm-looped-graph` and `vllm-looped-mtp` to compare graph replay and native MTP while using
the same base weights, loop, vectors, and context limit. The coding comparison uses matched
`xhigh` prompts and the offline functional grader. Graph replay and MTP raised the combined
recipe to 21.9 tok/s median. It passed 25/25 checks and took 240 seconds total to finish the
three tasks. The Hibana default passed the same checks in 132 seconds. [Loop speed trial](bench/2026-12-04-vllm-looped-speed/SUMMARY.md)

Stage `hibana-nvfp4-fp32` with `prepare` for a matched trial against the INT8 recurrent-state default.
The experimental recipe lets the existing automatic GDN backend select CuTe prefill. The trial
uses the existing weights, image, FP8 KV cache, and 262,144-token context setting. Measure the
shared KV pool and long-session concurrency because the FP32 state slots use more memory.

For an approved default change, `prepare-release` stages the proposed repo config with the deployed
baseline. `promote` deploys and validates the candidate, retains it after the validation command
succeeds, and returns to the prior active mode. On failure it restores the baseline configuration.

The [December 4 short coding trial](bench/2026-12-04-hibana-nvfp4/SUMMARY.md) measured three `xhigh`
requests per recipe at 110.2 tok/s median for Hibana W3, 95.3 tok/s for the NVFP4 hybrid, and 44.1 tok/s
for Salient. Both Hibana variants passed all 25 unit checks. The hybrid loaded in 59.0 seconds after
the CPU-only kernel prewarm.

The [262K release trial](bench/2026-12-04-hibana-262k/SUMMARY.md) verified the exact context boundary,
live API compatibility, and a shared 656,208-token KV pool on the measured boot. Two near-full
sessions and four half-window sessions reproduced full decode overlap on cached turns. A fifth
half-window session overlapped briefly in a cold burst with one KV retraction. Eight sessions at
about 32K input overlapped and passed their checks. See the report for cold versus cached latency
and rates per session.

The [FP32 prefill trial](bench/2026-12-04-hibana-fp32/SUMMARY.md) reduced median fresh 236K first-token
time from 83.50 to 76.86 seconds and passed the full 262,144-token window. FP32 admitted one of two
236K requests and three of four 131K requests at a time. The INT8 recipe remains the text default.

The [December 3 paired trial](bench/2026-12-03-hibana-paired/SUMMARY.md) measured 147.3 vs 58.4 tok/s
single-client greedy decode and 241.8 vs 95.0 tok/s total at four clients (Hibana W3 vs Salient). Both
passed the scored checks. Hibana W3 lost coherence on the sampled technical-prose prompts.

## Using it

```json
{"model": "qwen3.8-flash", "messages": [...]}
```

Turn thinking on for one request: `"chat_template_kwargs": {"enable_thinking": true}`.

## Measured on our Spark (2026-10-22, `scripts/bench.sh`, tonyd2wild 40-prompt harness, thinking off)

Raw results: [bench/2026-10-22-salient/](bench/2026-10-22-salient/SUMMARY.md). Upstream reported 71.3 median / 42.6 prose /
84 @6. **We reproduce it: 70.6 / 41.8 / 87.5 @6.**

| streams | per-stream decode | total throughput | prose / code per stream | TTFT |
|---|---|---|---|---|
| 1 | **70.6 tok/s** | 70.6 | 41.8 / **79.0** | 0.22 s |
| 2 | 48.2 | 65.5 | 32.7 / 50.3 | 0.30 s |
| 4 | 34.8 | 69.3 | 30.8 / 37.5 | 0.40 s |
| 6 | 27.4 | 87.5 | 20.4 / 29.9 | 0.47 s |
| 8 | 25.8 | 100.4 | 19.5 / 26.4 | 0.55 s |

- Prefill (cold, needle found every time): 14K → 5.7 s (2,479 tok/s), 56K → 21.4 s (2,641), 113K → 41.8 s (2,698).
- Cold start through the gateway: **360 s** (weights 117 s; model resident 73.5 GiB; KV pool 889,758 tokens = 3.4 full 262K requests).
- Smoke: tool call ✓, thinking on ✓, Anthropic `/v1/messages` ✓, 67.6 tok/s on code streamed to the laptop over Tailscale.
- Weak spot: total throughput only reaches ~100 tok/s at 8 streams, because the deep MTP drafting that wins at 1 stream
  helps less under load. If parallel agents become the main workload, benchmark a throughput recipe
  (plan step 5: AutoRound / v16b).

## Two-mode access

Content is the default mode; this recipe runs alone only in `text`. Both `text` and `qwen3.8-flash`
require owner/coding permission. A normal text request in content waits for a five-minute grace, safe
media drain and model load. Text remains while queued/running, then holds for 30 minutes after completion.
Explicit owner mode requests skip grace. The historical Salient numbers above were measured with
that recipe. See [modes](../../docs/modes.md) and the [registry](../../docs/registry.md).
