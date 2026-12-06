# Fish Audio Drama 3 runtime

Native ARM64 runtime for DGX Spark. Fish Audio's prebuilt CUDA image currently publishes an AMD64 manifest. This build uses Fish Audio's upstream Python lock and its CUDA 12.9 dependency set on the NVIDIA ARM64 CUDA runtime. The build takes Triton 3.7.1 from Spark's ComfyUI image. The upstream Triton 3.4.0 assembler failed to compile the GB10 FP8 kernel for SM121a. In r14 the Triton source is `karspark/comfyui:0.42.4-r17` (r15 is no longer on the box); both carry Triton 3.7.1 from the same pinned torch 2.13.0 cu130 wheel, and the build still asserts that version.

- Fish Speech source: `0f8a12e8a651062fdee9c33a894bdccd3a8513f1` from [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech).
- Deployed: `karspark/fish-drama-3:3.0.0-r21` with core r39. Four-lane decode behind the internal job adapter, with durable results, bounded transient memory and no-reference described voices.
- Mount the model read-only from `~/models/audio/fish-drama-3`. See the [model record](../../recipes/fish-drama-3/README.md).

To reproduce the image, prepare a build context with this Dockerfile and the pinned source under `upstream/`. Build on Spark with `docker build --platform linux/arm64 -t karspark/fish-drama-3:3.0.0-r21 <context>`. The build checks that the upstream server and client import and expose their command-line help. The verified build log is `~/scratch/fish-drama-3-r4-build.log`.

The offline smoke test passed on Spark's GB10. It checks the checkpoint mount and runs Fish's FP8 expert kernel on a small input. Full checkpoint load and reference-conditioned speech synthesis subsequently passed through karspark-core using runtime r5.

```bash
ssh spark 'docker run --rm -i --network none --gpus device=0 --memory 8g --memory-swap 8g -v "$HOME/models/audio/fish-drama-3:/model:ro" karspark/fish-drama-3:3.0.0-r4 python -' < engines/fish-drama-3/smoke-fp8.py
```

Historical runtime r6 used with FP32 DAC waveform decoding. It retains the original BF16 reference encoder and uses the same semantic and FP8 expert path. An offline test on Spark passed fixed tokens from the reference, the local render and a cloud render through the production decode wrapper. The result matched the standalone FP32 decoder within one PCM16 quantisation step. Two fresh reference-conditioned chunks succeeded through core in 35–36 seconds each at a reported peak GPU allocation of 46.0 GiB. In the first 30 seconds, median 7–14 kHz energy across six opening pauses fell from −84.4 to −102.3 dBFS. Listening review is pending.

Runtime r7 and r8 tested an FP32 encoder path and were not deployed. A controlled round trip of the original recording found that only 31.7% of the full token array matched between BF16 and FP32 encoding.

Runtime r10 is the r6 decoder path with Fish reference sampling on the `argmax` fallback. A job that omits them uses temperature 0.7, top-p 1.0, top-k 0 and `epsilon_cutoff` 0.001. Karthik chose these after hearing a full video with a 174-second reference. Capped sampling at top-p 0.7 and top-k 30 collapsed mid-sentence. Jobs can still set `temperature`, `top_p`, `top_k`, `epsilon_cutoff` and `fp32_encoder`. Send `epsilon_cutoff: 0` to turn the cutoff off.

## Runtime r13

Built from the same pinned upstream source and retaining r10 sampling and FP32 waveform decoding.
Reference caching is disabled; completed WAV/result files are fsynced before atomic publication.
The adapter returns transient CUDA allocations after success, pause, cancellation or failure, before
reporting the job complete. References above 180 seconds and malformed audio are rejected before inference. r13 adds clean malformed-audio errors to r12’s per-chunk scratch cleanup.

Core treats Fish as finish-only and never sends ComfyUI's `/v1/free` to it. User pause/cancel completes
the current chunk; resume reuses a completed WAV. The core memory policy and live measurements are in
[the recipe record](../../recipes/fish-drama-3/README.md) and
[the validation report](../../docs/content-validation.md).

Run `scripts/validate-fish-adapter.sh` for CPU-only lifecycle regressions in the pinned image. It loads
no checkpoint and mounts neither the GPU nor the Docker socket. Deployment runs it after building images.

## Runtime r14: described voices without a reference

A job with no `voice` input runs Drama 3 without reference audio. Upstream builds that prompt with the
system turn `convert the provided text to speech` (`DRAMA3_TTS_INSTRUCTION` in
`fish_speech/models/text2semantic/fish_omni/generate.py`). Drama 3 casts voices from text descriptions
held in the system turn (technical report arXiv 2610.18010, section 3 and appendix B), but upstream's
serving API has no field for one. The adapter therefore appends the job's `voice_description` to that
instruction, giving a system turn of `convert the provided text to speech\n\nVoice: <description>`.
The user turn stays `<|speaker:0|>` plus the text, and inline tags such as `[whisper]` are ordinary text.
The description is whitespace-collapsed, limited to 500 characters and may not contain `<|`.
Because one job runs at a time, the adapter sets the module-level instruction for that job and restores
the upstream value afterwards. Reference-conditioned jobs are unchanged and reject `voice_description`.
A described voice varies with seed and wording: render one 20–30 second clip per character and clone
later lines from it.

Live check on 2026-11-13 through core r34 (seed 20261113, the same 341-character line, no reference):
`young American woman, mid-20s, warm, playful` gave 24.6 s of audio at median F0 244 Hz in 54.7 s
(first job after the r14 load); `deep male voice, about 60, gravelly and slow` gave 27.0 s at 140 Hz in
33.2 s; no description gave 25.5 s at 221 Hz in 32.2 s. The description steers the voice. Cloning a new
line from the described clip as a reference then succeeded in 10.1 s (6.1 s, 297 Hz). Listening review
is pending.

## Runtime r15–r17

The adapter retains four CPU token tensors in a least-recently-used cache keyed by the SHA-256
of the reference WAV bytes, transcript and `fp32_encoder`. It bypasses the upstream hash table,
which stores encoded references even with its cache option off. The 180-second input limit also
bounds the size of each entry.

The model worker keeps one device-resident prefill snapshot of the common prompt prefix. It includes
backbone and tower attention keys and values, plus linear-attention recurrent and convolution state.
Reuse requires the exact same prompt rows through the checkpoint and through the tower's next-frame label.
The checkpoint rounds down to a full 128-row prefill block to preserve the original kernel shapes.
At the 8,192-row prompt limit the snapshot holds under 430 MiB of model-device tensors for this
checkpoint. GPU scratch is still released after each job. The r15 build takes Triton 3.7.1 from the retained
ComfyUI r21 image. Its Triton Python source matched the deployed r14 image by SHA-256.

In r15 the first reference encode after startup produced a different take and the cache retained
the cold codes. A forced re-encode of the same audio in the warmed process restored r14's seed-11
waveform with both a full prefill and the cached prefix. Applying seeded cuDNN settings before
encoding in r16 left the discrepancy in place. In an isolated GB10 codec test, the first BF16
encode of the 84.32-second reference agreed with the next encode on 85.2% of codec values. A
one-second silent encode before the reference made the first and repeat results identical.
r17 primes both encoder precisions on one second of silence before serving and discards the codes.

## Batched decode investigation

An isolated GB10 test used a small synthetic Drama 3 model with one FP8 MoE full-attention layer,
one FP8 MoE linear-attention layer and a codebook tower. The candidate prefills each prompt
without padding and then copies its KV, convolution and recurrent state into a batch lane. Decode
uses separate positions, attention masks, RAS windows and CUDA graph generators for each lane.
Standalone and per-lane generators produced identical exponential draws in a replay test. Reordering
four lanes, replacing three peers, and reducing the first two lanes from batch four to batch two
produced identical codes in the synthetic test.

Across batch one and batch four the same prompts and seeds matched only 5–12.5% of sampled codec
codes over 40 steps. Running the tower separately for each lane restored the first four steps in
this test, but agreement was still only 15–53.3% over the full run. The divergence persists past
the RNG and prompt-state checks. The sampler assigns noise in sorted-logit order, so small differences
in batched logits can change which token receives each draw and then compound autoregressively.
Batch shape and batch peers may change the take even with an identical seed. Exact codec parity is
not the acceptance test for the real checkpoint.

The isolated `Dockerfile.batch-test` candidate applies `batch-decode.patch` over r17. It
reuses r17's prefix snapshot for unpadded prefill into each lane, then decodes the tower and
backbone together with lane-specific positions, masks, RAS history and generators. Each lane
stops contributing audio at its own EOS or frame limit. The recurrence is frozen for finished
lanes, but fixed-width replay still computes those lanes until the last one finishes.
`tools/batch_quality.py` compares the r17 single-job path to three batches of four without
publishing a port or touching the production scheduler. The r17 baseline used one slot.
The CPU fixture `tools/check_batch_state.py` checks uneven prompt positions against independent
attention runs and checks that a stopped lane's convolution and recurrent state stay frozen.

### Real checkpoint, seed 11 (2026-12-05)

On GB10, the first 12 tagged PrepNavi Economy chapter 3 chunks used the same 84.32-second
BF16-encoded reference and an FP32 DAC. All 24 takes reached EOS. English Indic-Transcribe Core
word-error rate was 6.34% solo vs 6.23% grouped (corpus-weighted), and ECAPA mean cosine was
0.897 vs 0.896. An amplitude audit over 25 ms RMS windows measured a longest internal quiet gap of
1.17 s solo vs 1.22 s grouped. No new clipping, repeats or duration outliers were detected by the
waveform and transcript checks. Mean duration was 24.40 s solo vs 25.16 s grouped.

The 12 WAVs took 394.01 s solo vs 170.80 s in three groups of four (2.31×). The timer includes
reference encode, prefill, decode and WAV writes, but excludes checkpoint load/graph setup.
Useful aggregate decode throughput was 16.91 vs 43.81 codec frames/s, while mean per-lane decode
fell from 16.91 to 13.70 frames/s. Batch four peaked at 54.02 GiB allocated and 56.77 GiB PyTorch
CUDA-reserved. These are isolated process measurements, not proof of all live handoffs at the
180-second limit. The 60 GiB admission budget is unchanged. Batch peers can change the output even
with a fixed seed.

The r21 image leaves single-job inference on the r17 path. For four compatible queued jobs, the
adapter provides one group admission and one durable result per job. No public API or port was
added. Core r39 keeps the entire group in the shared media reservation. Clients should upload the
reference voice once and submit ready chunks together through core, using the same key, priority,
reference file ID, transcript, encoder and sampler settings. Groups of four decode together.
The engine does not wait for compatible peers or batch smaller groups. The [live handoff check](../../docs/content-validation.md#2026-12-05-fish-r21-co-resident-release)
peaked at 97.33 GiB and 83.8 °C with ComfyUI r21 resident and the Fish budget unchanged at 60 GiB.
