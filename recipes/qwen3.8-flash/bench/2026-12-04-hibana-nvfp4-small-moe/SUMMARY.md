# Small-batch NVFP4 decoding on one Spark

The `1.4.0-r4` candidate overlaps the shared expert with routing and routed expert work on a second
CUDA stream. It uses a pinned NVFP4 kernel at one to nine decode or verification rows. The comparison
with `1.4.0-r1` held the RadixArk checkpoint, 43 vectors at scale 0.5, distilled MTP draft, routing and
acceptance settings, eight slots, FP8 KV, INT8 recurrent state, and 262,144-token window fixed.

## Kernel checks

The isolated shared-expert overlap had bitwise parity across reused CUDA graphs. At nine verification
rows it reduced single-layer time from 546.8 to 527.2 μs in the full synthetic shape run.
On real layer-zero weights and routing with synthetic BF16 activations, the specialized NVFP4
kernel reduced routed-expert time from 267.4 to 248.7 μs at nine rows, and from 264.3 to 224.6 μs at
seven. At nine rows its relative L2 difference from CUTLASS was 0.28%. It was bitwise repeatable
between eager and graph replay. The integrated tests also checked a graph captured with every slot
empty, padding changes at replay, and the wider-batch CUTLASS fallback.
[Pinned CUDA source](https://github.com/SSHdotCodes/qwen-3.8-flash-next-pro6000/blob/8e5be4440eeea37d31994b0845d1344201de7741/serve/qwenfast/qf_moe.cu)

## Matched single-session coding

Each image served the same three requests through karspark-core at `xhigh`, temperature 0.7,
top-p 0.9, top-k 20, seeds 42 and 43, and a 6,144-token output cap. All six request hashes matched.
Rates count reasoning and visible completion tokens from the first to the last streamed token.
Native request logs independently matched the rates. The second seed reused the prefix on both
arms.

| Recipe image | Median decode tok/s | Range tok/s | Runs at 100+ | Functional checks | Sum of request times |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1.4.0-r1` | 90.13 | 85.84–95.75 | 0/6 | 41/50 | 267.22 s |
| `1.4.0-r4` | 103.57 | 97.58–106.11 | 4/6 | 50/50 | 229.07 s |

| Request | Prompt tokens | Seed | Control tok/s | Candidate tok/s |
| --- | ---: | ---: | ---: | ---: |
| Rolling activity | 194 | 42 | 92.66 | 106.11 |
| Free intervals | 294 | 42 | 85.84 | 105.26 |
| Ordered dispatch | 17,252 | 42 | 87.59 | 97.58 |
| Rolling activity | 194 | 43 | 94.00 | 104.22 |
| Free intervals | 294 | 43 | 95.75 | 102.92 |
| Ordered dispatch | 17,252 | 43 | 86.88 | 99.53 |

The median decode rate rose 14.9%. The estimated median speculative-round time fell from 43.0
to 39.3 ms using native emitted-token counts and decode timing. The candidate returned passing code
on all six requests. The control's seed-42 intervals request reached its output cap without usable
code. All three short greedy outputs matched byte for byte across the two images.

## Context and compatibility

The same fresh 236,490-token request used zero cached tokens on both images, matched by request
SHA-256, and passed the three retrieval checks and all 20 functional Python checks.

| Image | First token | Decode tok/s | Completion tokens | Complete response |
| --- | ---: | ---: | ---: | ---: |
| `1.4.0-r1` | 88.42 s | 119.42 | 982 | 96.63 s |
| `1.4.0-r4` | 87.25 s | 130.97 | 1,448 | 98.30 s |

The candidate decoded faster and generated a longer answer on this sample. It also accepted
262,143 uncached input tokens and generated one token in 109.77 seconds, reaching the full window.
Anthropic Messages and token counting passed. The vision probe identified the green image, and two
and eight simultaneous short chat requests all returned their requested labels with the expected
number of active streams observed.

## Deployment

The trial kept r4 as the text default after the live checks. Fish and ComfyUI both reached ready in
the prior content mode. The change used one approved karspark-core restart and the installed weights.
