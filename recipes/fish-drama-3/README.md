# Fish Audio Drama 3

| Item | Value |
| --- | --- |
| Checkpoint | [fishaudio/drama-3 at 78e5ab79](https://huggingface.co/fishaudio/drama-3/tree/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216) |
| Full revision | `78e5ab79e49aa9a25abe8799eff2c4d73a1c3216` |
| Weights | `~/models/audio/fish-drama-3` (41,502,571,262 bytes) |
| Runtime | [Native ARM64 Fish Speech image](../../engines/fish-drama-3/README.md) |
| Status | All 25 files passed upstream checksum verification. Runtime r13 uses the tested ARM64 FP8 path, disabled reference caching, durable results and per-chunk CUDA scratch cleanup. Defaults: temperature 0.7, top-p 1.0, top-k 0, `epsilon_cutoff` 0.001; jobs can override them. |

Fish Audio specifies at least 48 GB GPU memory for the official FP8 weights. The pinned checkpoint includes its codec. Review the [license in the pinned checkpoint](https://huggingface.co/fishaudio/drama-3/blob/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216/LICENSE) before production use.

Fetch with `bash scripts/fetch-model.sh fishaudio/drama-3 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216 audio/fish-drama-3`. Check `~/models/audio/fish-drama-3.fetch.log` for `FETCH-OK`.

## Clone comparison

Use the same clean 10–15 second Indian English recording in both models. Save the exact transcript beside it for Fish Speech. Generate the same English narration without performance tags on the first pass. Start with the E-L01 opening, which includes Vajpayee, Pokhran, and Rajasthan. Then use a longer section with questions and pauses. Listen for accent, names, pauses, pitch variation and consistency across paragraphs. Keep the reference and results local to the project.

Fish Speech uses `tools/api_server.py --llama-checkpoint-path /model --device cuda:0` with the model mounted at `/model`. Its client accepts the clip and its exact transcript through `--reference_audio` and `--reference_text`. Use `--reference_speaker 0` and prefix the synthesis text with `<|speaker:0|>`. See [Fish Audio's inference guide](https://speech.fish.audio/inference/).

Submit Fish jobs to core with `type=speech`, `model=fish-drama-3`, the reference file ID as `voice`, and its transcript as `voice_text`. To design a voice without a recording (r14), omit both and optionally send `voice_description` (up to 500 characters); see [the engine README](../../engines/fish-drama-3/README.md#runtime-r14-described-voices-without-a-reference). The content mode keeps Fish beside ComfyUI and loads the checkpoint and serves one short chunk at a time through the internal job adapter. In the initial run on GB10, startup took about four minutes and the first cloned chunk took 40 seconds with a 41.3 GiB peak GPU allocation.

## Deployed content runtime

Recipe `fish-drama-3:speech`, image `karspark/fish-drama-3:3.0.0-r14`, loopback port 10054, in default
`content` mode beside ComfyUI. The recipe declares a **60 GiB** budget and container RAM/swap cap;
ComfyUI declares 50 GiB. Container limits alone do not bound every unified-memory CUDA allocation.

Runtime r13 disables reference caching, returns transient CUDA allocations after every chunk, and
fsyncs completed WAV/result data. It retains r10 sampling defaults and FP32 waveform decoding.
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
