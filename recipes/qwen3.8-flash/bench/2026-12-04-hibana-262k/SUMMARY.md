# Hibana NVFP4 at 262K on one Spark, 2026-12-04

The trial used `karspark/hibana-nvfp4:1.4.0-r2` with eight request slots and a 262,144-token
prompt-plus-output window. The engine reached readiness in 79.3 seconds and allocated 656,208
shared KV pages and 96 recurrent-state slots. Every inference request passed through karspark-core.
Chat Completions, the OpenCode and native reasoning fields, and Anthropic Messages and token counting
passed their live checks.

The exact-capacity request passed twice. Core reported 262,143 input tokens and one generated token,
for a total of 262,144 in 102.3 and 102.8 seconds. On a semantic test at 258,131 input tokens, the model
found both uniquely labelled references and returned valid JSON in 92.8 seconds. An earlier
258,764-token test with numbered records correctly retrieved the early record and returned the
neighbor immediately before the second target.

## Independent cold sessions

The speed waves enabled `xhigh` reasoning, temperature 0.7, top-p 0.9, top-k 20, seed 42 and a
512-token output cap. Prompts used distinct synthetic archive prefixes. Decode counts include
reasoning and use the first to last output chunks. Concurrent prompt processing can interrupt an
already streaming request, so client-observed decode speed includes those gaps. Combined wall speed
divides all completion tokens by the full wave time, including prompt processing and queuing.

| Input per request | Submitted | Peak decode overlap | First-token range | Median decode tok/s per request | Combined wall tok/s | Checks passed |
|---|---:|---:|---:|---:|---:|---:|
| ~32K (12.5%) | 8 | 8 | 23.0–94.5 s | 9.2 | 24.3 | 8/8 |
| ~131K (50%) | 1 | 1 | 43.7 s | 116.1 | 5.7 | 1/1 |
| ~131K (50%) | 2 | 2 | 57.7–96.1 s | 44.5 | 6.3 | 2/2 |
| ~131K (50%) | 4 | 4 | 103.6–193.3 s | 11.5 | 6.5 | 4/4 |
| ~131K (50%) | 5 | 5 | 199.7–240.0 s | 20.4 | 6.9 | 4/5 |
| ~236K (90%) | 1 | 1 | 83.7 s | 124.3 | 3.5 | 1/1 |
| ~236K (90%) | 2 | 2 | 110.4–183.0 s | 41.9 | 3.5 | 1/2 |
| ~236K (90%) | 3 | 2 | 111.0–277.6 s | 4.8 | 3.9 | 1/3 |

Five independent half-window prompts occupied 655,407 tokens before output. Their decode overlapped
for 5.9 seconds, and Hibana recorded one KV retraction under the pressure. Four half-window sessions
leave room for longer replies. When three near-full sessions arrived together, Hibana admitted two
and queued the third. It completed all three streams. The eight shorter sessions also overlapped and
passed all eight checks.
The structured checks require the exact record and a matching small function. Scores show these
specific samples, with one wave per cell.

## Follow-up turns with cached history

The follow-up repeats the original user message and model reply, then appends a new lookup. Earlier
trials that edited the last user message in place reused only 0–64 tokens in the single-session
controls and took about as long as cold prompts. Append-only turns reused almost all the context.

| Input per request | Sessions | Cached input per request | First-token delay | Median decode tok/s per request | Combined wall tok/s |
|---|---:|---:|---:|---:|---:|
| ~32K (12.5%) | 8 | 33,025 of 33,118 median | 1.72 s median | 43.1 | 221.3 |
| ~131K (50%) | 1 | 131,322 of 131,415 | 1.13 s | 118.7 | 68.3 |
| ~131K (50%) | 4 | 131,335 of 131,649 median | 2.42 s median | 63.1 | 132.9 |
| ~236K (90%) | 1 | 236,236 of 236,329 | 0.63 s | 135.0 | 88.1 |
| ~236K (90%) | 2 | 236,441 of 236,534 median | 1.06 s median | 95.2 | 135.2 |

All five follow-up groups had full decode overlap and passed each structured check. The per-request
decode ranges were 36.7–52.7 tok/s for eight at 32K, 44.6–76.8 tok/s for four at 50%, and 80.0–110.4
tok/s for two at 90%. Cold single-session 90% decode across both trials ranged from 96.0 to 124.3
tok/s, with 83.7–84.1 seconds to first token. The four-session cold half-window rate ranged from
2.9 to 64.9 tok/s in the main trial because the engine interleaved prefill with decode.

All 42 streams in the first matrix and all 32 in the append-only matrix matched native engine logs
on request timing and exact prompt, cached, and completion counts. Gateway rates and native rates
use different timing boundaries. The engine reported zero host-memory admission holds during the
recorded test intervals. Pool size is measured for this boot. Speed waves used at most 512 completion
tokens per request.

After validation, the runner retained Hibana NVFP4 as the text default and returned the Spark to
content mode. Fish and ComfyUI both reached ready. The promotion required one karspark-core restart.
