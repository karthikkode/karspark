# Fish Audio Drama 3 runtime

Native ARM64 runtime for DGX Spark. Fish Audio's prebuilt CUDA image currently publishes an AMD64 manifest. This build uses Fish Audio's upstream Python lock and its CUDA 12.9 dependency set on the NVIDIA ARM64 CUDA runtime. The build takes Triton 3.7.1 from Spark's ComfyUI image. The upstream Triton 3.4.0 assembler failed to compile the GB10 FP8 kernel for SM121a. From r14 the Triton source is `karspark/comfyui:0.42.4-r17` (r15 is no longer on the box); both carry Triton 3.7.1 from the same pinned torch 2.13.0 cu130 wheel, and the build still asserts that version.

- Fish Speech source: `0f8a12e8a651062fdee9c33a894bdccd3a8513f1` from [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech).
- Build tag: `karspark/fish-drama-3:3.0.0-r14`. Includes the core job adapter, durable results, bounded transient memory and no-reference described voices.
- Mount the model read-only from `~/models/audio/fish-drama-3`. See the [model record](../../recipes/fish-drama-3/README.md).

To reproduce the image, prepare a build context with this Dockerfile and the pinned source under `upstream/`. Build on Spark with `docker build --platform linux/arm64 -t karspark/fish-drama-3:3.0.0-r14 <context>`. The build checks that the upstream server and client import and expose their command-line help. The verified build log is `~/scratch/fish-drama-3-r4-build.log`.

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
