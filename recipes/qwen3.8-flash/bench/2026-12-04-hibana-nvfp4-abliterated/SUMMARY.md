# Single-pass Hibana NVFP4 with abliteration on Spark

The candidate adds the existing 43 Mambavtt residual vectors to the native Hibana
NVFP4 target. It keeps the original checkpoint, distilled MTP draft, eight shared request slots,
vision, INT8 recurrent state, and a 262,144-token request window. The Triton projection uses
FP32 arithmetic with one final cast. Synthetic GPU tests matched the reference across prefill,
decode and verification shapes and exercised replay with fresh inputs.

The saved control is the matched Hibana NVFP4 run from the earlier loop speed trial. The three
coding requests have the same prompts, `xhigh` reasoning, temperature 0.7, top-p 0.9, top-k 20,
seed 42 and 6,144-token output cap. The functional grader uses the same 25 checks. Decode rates
count completion tokens between the first and last generated chunks.
[Control trial](../2026-12-04-vllm-looped-speed/SUMMARY.md) · [Coding harness](../../../../bench/flash-next/CODING.md)

## Full-strength trial

At scale 1 the engine loaded in 75.2 seconds and logged all 43 vectors on the single-pass target.
The trial verified the full window with 262,143 raw input tokens and one generated token in 108.61
seconds. It also returned the correct colour from a synthetic image and served eight active short
chat requests at once. Anthropic Messages and token counting returned valid envelopes. The initial
32-token Anthropic generation probe reached its cap with thinking enabled and returned no visible text.

| Recipe | Median decode tok/s | Range tok/s | Completion tokens | Total wall seconds | Checks |
|---|---:|---:|---:|---:|---:|
| Hibana NVFP4 | 91.60 | 90.56–92.90 | 11,436 | 131.78 | 25/25 |
| Hibana NVFP4 with scale 1 | 93.18 | 90.29–100.32 | 11,967 | 132.41 | 16/25 |

The free-intervals request reached the 6,144-token cap and returned prose that failed Python
parsing. It accounted for all nine missed checks and for the candidate's highest token rate.
Both other tasks passed. The promotion gate rejected scale 1 and started restoration of the
baseline configuration.

## Half-strength trial

The engine loaded in 67.3 seconds at scale 0.5. All three coding requests finished naturally.
This trial measured one sampled answer per prompt and recipe.

| Recipe | Median decode tok/s | Range tok/s | Completion tokens | Total wall seconds | Checks |
|---|---:|---:|---:|---:|---:|
| Stock Hibana NVFP4 | 91.60 | 90.56–92.90 | 11,436 | 131.78 | 25/25 |
| Hibana NVFP4 with scale 0.5 | 91.97 | 89.96–95.91 | 10,902 | 123.74 | 25/25 |

| Task | Input tokens | Stock decode / wall seconds | Scale 0.5 decode / wall seconds |
|---|---:|---:|---:|
| Rolling activity | 194 | 92.90 / 23.50 | 89.96 / 20.40 |
| Free intervals | 294 | 91.60 / 49.62 | 95.91 / 45.51 |
| Ordered dispatch | 17,252 | 90.56 / 58.67 | 91.97 / 57.83 |

The half-strength arm used 4.7% fewer tokens and finished 6.1% sooner across these tasks.
The free-intervals request passed all nine checks. The five benign smoke requests returned the
requested text. Anthropic token counting and a message with thinking explicitly disabled passed.
The vision request identified a synthetic green square. Two and eight simultaneous short chat
requests each reached the corresponding number of active requests and returned useful replies.

The exact context request matched the scale 1 request byte for byte. It used 262,143 input
tokens and generated one token in 110.23 seconds. Hibana's native request logs matched the
client decode rates to one decimal place on all three coding tasks.

The alesha-pro and Titus loop checkpoints were removed from the Spark. The pinned residual
vector pack retained its verified SHA-256.

The half-strength recipe became the normal text recipe. Fish and ComfyUI returned to ready
in content mode. The full-strength trial used two approved core restarts, including rollback.
The half-strength trial used one approved core restart.
