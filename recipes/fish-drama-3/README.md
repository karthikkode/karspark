# Fish Audio Drama 3

**Live candidate on 2026-12-15** — Core r50 runs Fish r21 beside ComfyUI r31 in `content`.
The [registry](../../docs/registry.md) records the comparison with commit `b440119`.
The [mixed-workload memory check](../../docs/content-validation.md#pending-content-validation)
remains open and `content_memory_validated` is false. Use `scripts/deploy.sh --check` for a
read-only comparison and follow the [deployment standard](../../docs/standard.md).

| Item | Value |
| --- | --- |
| Checkpoint | [fishaudio/drama-3 at 78e5ab79](https://huggingface.co/fishaudio/drama-3/tree/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216) |
| Full revision | `78e5ab79e49aa9a25abe8799eff2c4d73a1c3216` |
| Weights | `~/models/audio/fish-drama-3` (41,502,571,262 bytes) |
| Runtime | [Native ARM64 Fish Speech image](../../engines/fish-drama-3/README.md) |
| Status | All 25 files passed upstream checksum verification. Runtime r21 uses the ARM64 FP8 path, four compatible decode lanes, bounded reference caches, durable results and CUDA scratch cleanup. Defaults: temperature 0.7, top-p 1.0, top-k 0, `epsilon_cutoff` 0.001; jobs can override them. |

Fish Audio specifies at least 48 GB GPU memory for the official FP8 weights. The pinned checkpoint includes its codec. Review the [license in the pinned checkpoint](https://huggingface.co/fishaudio/drama-3/blob/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216/LICENSE) before production use.

Fetch with `bash scripts/fetch-model.sh fishaudio/drama-3 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216 audio/fish-drama-3`. Check `~/models/audio/fish-drama-3.fetch.log` for `FETCH-OK`.

## Clone comparison

Use the same clean 10–15 second Indian English recording in both models. Save the exact transcript beside it for Fish Speech. Generate the same English narration without performance tags on the first pass. Start with the E-L01 opening, which includes Vajpayee, Pokhran, and Rajasthan. Then use a longer section with questions and pauses. Listen for accent, names, pauses, pitch variation and consistency across paragraphs. Keep the reference and results local to the project.

The [deployed recipe](speech.yaml) runs `job_server.py` with the model mounted at `/model`.
Core is the only client endpoint.

Submit Fish jobs to core with `type=speech`, `model=fish-drama-3`, the reference file ID as `voice`, and its transcript as `voice_text`. Upload the reference once and submit ready independent chunks together with `POST /v1/jobs/batch` or MCP `submit_batch`. To design a voice without a recording (r14), omit both and optionally send `voice_description` (up to 500 characters). See the [engine README](../../engines/fish-drama-3/README.md#runtime-r14-described-voices-without-a-reference). Content mode keeps the Fish checkpoint resident beside ComfyUI. In the initial single-lane run on GB10, startup took about four minutes and the first cloned chunk took 40 seconds with a 41.3 GiB peak GPU allocation.

## Deployed content runtime

Recipe `fish-drama-3:speech`, image `karspark/fish-drama-3:3.0.0-r21`, loopback port 10054, in default
`content` mode beside ComfyUI. The recipe declares a **60 GiB** budget and container RAM/swap cap;
ComfyUI declares 50 GiB. Container limits alone do not bound every unified-memory CUDA allocation.

Runtime r21 retains r17's cache of four encoded references on CPU and one prompt-prefix snapshot on the model device.
Fish returns transient CUDA allocations after every chunk and fsyncs completed WAV/result data.
It retains r10 sampling defaults and FP32 waveform decoding.
`pause: finish` lets a chunk finish for a transition, preemption or thermal request. User pause/cancel
is acknowledged after synthesis; resume reuses a completed WAV. One job accepts 1–700 text characters,
a voice recording of at most **180 seconds**, and its exact transcript (up to 4,000 characters).

Core serializes Fish and all ComfyUI work, including model loading. Before fresh Fish work it evicts
an idle ComfyUI family, verifies acknowledgement, and waits up to 60 seconds for at least **60 GiB
available whole-box memory**. Insufficient headroom fails the job before synthesis. Reattaching an
executing job preserves sibling cache state. The Fish checkpoint stays loaded throughout content mode.

The initial 2026-11-09 r30 validation OOM-killed core with LTX cached and a 176-second FP32 reference;
an automatic retry after the cache was lost was not a pass. The r31 preflight then refused allocation
safely because older Fish scratch memory remained reserved. Runtime r12 added per-chunk cleanup; r13 rejects malformed reference audio cleanly before starting inference.
The corrected core r32/Fish r13 run synthesized 700 characters with a 176.03-second FP32 reference
in 103.35 active seconds, peaking at 92.60 GiB whole-box use. A following short-reference chunk
completed in 8.08 seconds at 59.59 GiB peak. Both passed on their first attempt without OOM/restart.
See [content-validation.md](../../docs/content-validation.md) for exact inputs, thermal limits,
startup/runtime costs and the release evidence. Older r10 whole-box samples (54.8 GiB typical,
64.8 GiB p99, older outlier 87.4 GiB) came from a different residency profile and are historical only.

## Reference cache benchmark

On 2026-12-05, the first four PrepNavi chapter 3 chunks used the same 84.32-second BF16 reference
and seeds 11–14. The r14 times below are the first four jobs of an eight-job submission. r17 received
four jobs together. Its first reference lookup missed, then the three warm jobs skipped about 1.1 s
of reference encoding and reused 2,176 prompt rows.

| Seed | Core run time r14 → r17 | Prefill r14 → r17 | Fish semantic frames/s r14 → r17 | Audio duration |
| --- | ---: | ---: | ---: | ---: |
| 11 | 44.24 → 44.27 s | 3.52 → 4.24 s | 15.40 → 15.05 | 28.235 s |
| 12 | 40.24 → 35.19 s | 3.49 → 0.31 s | 15.28 → 16.66 | 26.146 s |
| 13 | 38.23 → 34.26 s | 3.50 → 0.30 s | 15.21 → 16.66 | 24.892 s |
| 14 | 42.25 → 38.19 s | 3.51 → 0.31 s | 15.38 → 16.68 | 28.189 s |

The Fish semantic rate includes prefill. r17 logged 16.82 frames/s for decode alone on all four
jobs. All four WAV pairs matched in duration and had sample and log-spectral correlation of 1.000.
Fish reported 46.0 GiB peak GPU allocation during semantic generation on r14 and 46.2 GiB on r17.

The four matched jobs generated 107.46 audio seconds. From first start to last finish they took
164.96 s on r14 and 151.93 s on r17, or 0.651 and 0.707 audio seconds per second. From submission,
they took 207.00 s and 255.80 s, or 0.519 and 0.420 audio seconds per second. The r17 batch waited
104 s for its first slot behind live image work, versus 42 s for the r14 baseline. The full r14
eight-job run took 346.78 s and produced 197.65 audio seconds (0.570 audio seconds per second).
The [batched decode investigation](../../engines/fish-drama-3/README.md#batched-decode-investigation)
includes the isolated real-checkpoint comparison that preceded the live release.

## Four-lane r21 runtime

The Fish recipe sets `slots: 4`. Core r39 introduced four-lane scheduling. Core serializes each group with ComfyUI work.
Four ready requests must share the same API key, effective priority, uploaded reference file ID,
exact transcript, encoder precision and sampling settings. Fewer or incompatible jobs, retries and
described voices use r17's single-job path. Core does not delay ready jobs to fill a group.
The waveform depends on the group even for a fixed seed.

In the isolated real-checkpoint benchmark, 12 takes took 394.01 s solo and 170.80 s grouped (2.31×).
Corpus WER was 6.34% vs 6.23%, average ECAPA was 0.897 vs 0.896, and there were no new detected
audio failure types. Peak CUDA allocation/reservation in batch four was 54.02/56.77 GiB with an
84.32 s reference. The 60 GiB budget stays in place. The December 5 handoff check on
core r39, ComfyUI r21 and Fish r21 peaked at
97.33 GiB and 83.8 °C across Fish, Klein, ESRGAN and LTX. The post-LTX group finished
four jobs in 73.36 s. Four-lane memory at the 180 s reference limit is still unmeasured.
See [release evidence](../../docs/content-validation.md#2026-12-05-fish-r21-co-resident-release)
and [implementation details](../../engines/fish-drama-3/README.md#batched-decode-investigation).
