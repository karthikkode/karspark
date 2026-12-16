# Lessons from the first setup (July–October 2026)

Everything here was learned the hard way on this box before the 2026-10-22 wipe. Read it before
re-adding a model. The full pre-wipe audit (unit files, launch scripts, the prefix-cache patch) is in git
history at commit `f64547d`.

## Deployment drift (2026-12-15)

The running r50 service matched `b440119` on the ACE Music branch. Local main selected r41,
origin/main selected r22, and the last measured content release used r39. Deploying from the
nearest checkout would have removed live functionality. A matching tag alone also could not
establish which sources were running, especially when tests mounted the working tree over an image.
Use [the release procedure](standard.md#release-procedure) and `scripts/deploy.sh --check`.
The memory gate stays separate from code and image verification.

## Fish reference caching (2026-12-05)

- Prime the DAC encoder before caching reference tokens. In an isolated GB10 test the first BF16
  encode agreed with later encodes on 85.2% of codes despite identical cuDNN settings. One second of
  silence before encoding the reference made the first and repeat codes identical. In a warmed
  r15 process, a fresh encode recovered the r14 seed-11 WAV with both full and cached prefill.
  r17 primes both reference encoder precisions at startup. See the [engine README](../engines/fish-drama-3/README.md).

## Talking video (2026-11-13)

- **Generate the mouth from the audio; don't place audio on a silent clip.** LTX's mouth motion on a
  silent clip is random short bursts, so lines measured onto it drifted onto the listener and laughs didn't
  match. `talking_video` freezes the speech in LTX-2.5's audio latent (template `video_ltx2_3_ia2v`) and
  generates only the picture. No new weights, ~33–60 s a clip once LTX is loaded (114 s cold).
- **Camera words move the framing.** "Very slow push in" plus a mention of "his girlfriend beside him"
  pulled back and brought her into a close-up. "Locked camera: the framing stays exactly as in the first
  frame" held it. Talking clips still drift more than silent i2v; prefer `last_frame` when framing matters.
- **Re-noising a clip does not re-sync it.** At strength 0.6 and 0.9 (with and without a lower-face mask)
  the old mouth motion survived: the lips stayed shut through the first sentence exactly where the silent
  clip had them shut. Re-rendering between the clip's own first and last frames with the frozen audio did
  sync. Strength 1.0 with the mouth mask (the whole lower face fully re-noised) failed the same way:
  lips shut for frames 0–54 under speech, opening only where the old clip opened, openness correlation
  −0.09. The VAE-encoded frames carry the motion even at full noise inside the mask. So `strength`/`mask`
  were removed (ComfyUI r20); a `video` re-sync is always the first/last-frame re-render (correlation
  +0.46, mouth opens with the first word and closes in the gap). It is seed-dependent: the r20 smoke run
  (seed 2009, same clip and line) kept the lips shut for the first 0.9 s of speech, opened late into the
  gap and moved through the silent pause. Render two or three seeds and pick by eye.
- **Small faces don't articulate.** In the 576×1024 wide two-shot (mouths ~25 px), Ethan smirked
  through his line and only opened his mouth after it. At 704×1280 with "is talking … his mouth opening
  and closing with every syllable" and "she is not talking … lips together", only Ethan's mouth moved,
  though coarsely (an overacted "O"). Render two-shots at 704×1280+ and name the listener as silent.
- **The prompt sets a laugh's size; the audio only times it.** "She laughs … shoulders bounce" gave a big
  head-back laugh held open through the quiet gaps of a soft laugh track. "A small, soft, breathy giggle"
  gave a closed-lip smile with no visible beats. Describe the size you want and check it by eye.
- Talking clips also gave occasional one-eye winks, as silent LTX does; re-roll the seed.

## Transcription integration (2026-11-09)

- Match the pinned recognizer's preprocessing. Indic-Transcribe requires torchaudio's
  `sinc_interp_hann` resampling/rounding; a generic FFmpeg resample and PCM16 intermediate introduce
  an avoidable difference. CPU tests compare samples and long-form boundaries against upstream.
- The upstream long-form convenience path can collapse repeated phrases. Retakes/repetitions matter
  to editing pipelines: preserve raw chunks and flag loops instead. Inspect EOS before accepting a
  text-only decode, so token-cap termination cannot masquerade as a complete transcript.
- Native-script code-mixed output and Latin English references are different scoring contracts.
  Keep raw WER visible and explain the mismatch; do not transliterate references after seeing model
  output to improve its score. A completed job or empty anomaly list is not verified recognition.

## Speaker similarity (2026-11-27)

- A clone take can drift in voice and accent with every word right: PrepNavi's `c1-08-s37` passed Whisper
  (WER 0) and a local mel/MFCC timbre check. ECAPA-TDNN (VoxCeleb) put it lowest of 435 takes (0.53 vs a
  0.89 median) and found its sibling `c1-08-s11` just as low, unheard until then.
- Judge a take against its sibling seeds, not only a fixed number. Scores fall with take length (under
  8 s median 0.82) and with the text: when all seeds dip in the same window, it is the script, not drift.
- Keep the worker out of family accounting and exit it per job: a resident CUDA context next to Fish
  would eat into Fish's 60 GiB available-memory preflight.

## Hardware facts (GB10)

- **121 GiB unified memory**: CPU and GPU share it, so "VRAM" and RAM are the same pool. One big tenant at a
  time. Use `Conflicts=` plus `spark-bin/gpu-residency`, never a fixed sleep.
- Single-stream decode is memory-bandwidth-bound (~225 GB/s real). Smaller weights decode faster, so
  NVFP4 is the native, fastest format on sm_121.
- The Wi-Fi link is flaky. For HF downloads set `HF_HUB_DISABLE_XET=1` and wrap them in a resume loop.
  Check state before you retry anything that starts a process.
- `sudo` needs the password, so prefer `systemctl --user` units with linger on.

## LLM serving

- **Qwen3.8-Flash-Next (176B MoE, NVFP4)** fits on one Spark only with the **PLE-mmap overlay**, which serves
  the 44 GiB n-gram table from NVMe. The recipe was `hasso5703/dgx-spark-qwen38` v1.4 (`flash` target), on the
  official `vllm/vllm-openai:qwen38-flash-next` image. Measured: ~30 tok/s code, ~24 prose, ~2,200 tok/s
  prefill @60K, 262K ctx, MTP with 2 speculative tokens. The ~31 tok/s ceiling is MoE launch overhead, so
  tuning flags can't beat it.
  - Required flags: `-cc.cudagraph_mode=PIECEWISE` with the PLE op in splitting_ops, FlashInfer autotune off.
  - Prefix caching needed two vLLM patches on sm_121: vllm#48375 (drop the last cached page under MTP) and
    vllm#53142 (mamba block-size seed). Bake them in with a Dockerfile, not `docker commit`.
  - Failed to start: FULL cudagraphs, PLE CPU offload, fp8 KV cache. FP8-hybrid checkpoint: no win, reverted.
- **Recurrent depth on Flash-Next (December 4).** The best two-pass vLLM recipe passed 25/25 coding
  checks and produced 57% fewer tokens than stock Hibana on three matched tasks. It still took 240 s
  against 132 s. The Titus merge decoded at 22.5 tok/s and took 283 s. Looping may pay off more in
  smaller models. These Spark trials measure Flash-Next end to end across different engines and
  leave the effect of model size open. [Loop speed trial](../recipes/qwen3.8-flash/bench/2026-12-04-vllm-looped-speed/SUMMARY.md) · [Titus trial](../recipes/qwen3.8-flash/bench/2026-12-04-vllm-looped-titus/SUMMARY.md)
- **Qwen3.8-27B NVFP4 (dense)**: vLLM with MTP (3 tokens), or SGLang + DFlash2 at ~50 tok/s on code. The
  prose cost is 2–3× on any drafter.
- Put a **keepalive proxy** in front of agent clients. Tool-call parsers buffer arguments and go silent for
  minutes, and client stall detectors drop the stream. Send the official Anthropic `ping` event, not SSE comments.
- Hermes/agents: set `max_tokens` per custom model, or the 64K default output reservation overflows the context.
- After a core restart, core doesn't know which model family ComfyUI still holds. It used to skip the
  `/v1/free` then; FLUX (32 GB) stayed loaded next to the planner and the first speech job died with CUDA OOM
  (2026-10-24). Core now frees whenever the loaded family is unknown (r14).
- A thinking model's reasoning counts toward `max_tokens`. With a cap, Qwen3.8-27B spent all 16K tokens of a
  chapter reasoning and returned an empty answer (2026-10-23). Core now sets no cap; the context window is the
  limit, and `loopguard.py` stops exact repetition loops instead.
- **Hard power-off under video load (GB10 defect).** The box died with no log twice in 34 h: 2026-10-23 16:05,
  and 2026-10-24 01:49 on clip 16 of a 60-clip LTX run (about 2 min of full load per clip, 30 s gaps). No
  panic, Xid, thermal or OOM message; the journal stopped mid-flight and the box stayed off until
  power-cycled. The 1 s telemetry logger (since removed) ended at GPU 82 C / 70 W / 96 %, hottest
  ACPI zone 93 C; that night peaked at zone 97.5 C, GPU 90 C. This is the known GB10 thermal hard cut. Fixes:
  - `host/gb10-clock-cap.service`: `nvidia-smi -lgc 300,2200`, which removed it for others at a cost of
    about 5-9 %.
  - core's thermal guard (r15): media starts below 80 C and pauses at 92 C.

  After the power cut, the clip that was running could not resume: its pause checkpoint had been renamed into
  place but never fsynced, so it was empty (`EOFError: Ran out of input`). r8 fsyncs checkpoints before the
  rename, and sets an unreadable one aside and redoes that stage.
  Read the ACPI zones: nvidia-smi read 8-15 C under them. A client-side "wait below 70 C on nvidia-smi" guard
  did not prevent this crash.
- **Don't restart core during a mode switch.** A deploy in the middle of a switch to creative brought core back to
  the saved mode, coding, and it reloaded Flash-Next (2026-10-24, about 10 min lost). `deploy.sh` checks
  health and owner status and refuses a busy restart. Use `--wait-idle` for an approved wait.
- Llama + vLLM `llama3_json` allows only one tool call per turn, which is a bad fit for parallel-tool agents.

## Images (ComfyUI)

- FLUX.2 dev NVFP4 + Turbo LoRA at 6 steps with 0.25 MP references: a 2.36 MP image in ~48 s.
- **Never** `--highvram` or `--gpu-only` on GB10. They pin page-locked memory and hung the machine
  (`NV_ERR_NO_MEMORY`). Use `--reserve-vram 16 --disable-pinned-memory`. Retried by mistake on 2026-10-24 (with
  `--disable-pinned-memory`): it didn't hang, and LTX clips ran ~10 % faster once resident, but every family swap
  reloaded from disk for minutes (LTX 345 s, FLUX 3 klein 221 s against 23 s). Still never.
- **Where an LTX-2.5 i2v clip's time goes** (~5 s at 1280x704, ~105 s): Gemma text encoder staging + encode ~20 s,
  stage 1 sampling 15 s, stage 2 28 s, tiled VAE decode + save ~40 s. Sampling is under half the clip, so
  sampler speedups barely move it. Measured 2026-10-24 on scene 4 of the anime test, same prompts and seeds:
  - NVFP4 transformer (`Lightricks/LTX-2.5` `ltx-2.5-22b-distilled-transformer-nvfp4`, native `scaled_mm_nvfp4`):
    106–110 s, slower than int8-convrot. Not used.
  - SageAttention 2.2.0 built for sm_120 (runs on sm_121 with a dispatch patch): the kernel is 1.5x faster than
    SDPA in isolation (cos 0.9993), but clips took 108–111 s against 101–110 s without it. Not used.
  - LTX temporal x2 latent upscaler (sample at 12 fps, double to 24): 69–85 s, but the framing drifts (heads cut
    off), the fox smears and grain appears. Not used.
  - VAE decode tiles: 512/64 t64/16 (the template) 38 s, 1024 t136 31 s, untiled 33 s. Compute-bound.
- **FLUX 3 Image Klein copies its reference into every shot.** Given the character sheet, an establishing shot
  whose prompt names no character came back with the girl standing in it (FLUX.2 left her out). Pass the sheet
  only to shots that show the character. Identity held as well as FLUX.2's at 18 s against 63 s a keyframe.
- **FLUX 3 Klein takes texture words literally.** Our anime style line ("painterly backgrounds, soft watercolor
  textures") gave blotchy dry-brush patches and paper grain on every klein image; FLUX.2 read the same words as a
  soft look. Same seeds: int8 weights instead of NVFP4, 2.3 MP instead of 0.9 MP, and 28 steps instead of 16 all
  kept the texture. Dropping those words and asking for "smooth flat cel colours, crisp line art, no grain, no
  paper texture" removed it.
- **2.5D storytelling instead of a video model (benchmark, 2026-10-25).** A narrated 8 min 55 s anime film at
  1080p, 78 shots, made from still keyframes animated outside the box: per-shot depth parallax, camera moves,
  cut-out characters that breathe and sway, particle effects. The caller's code, not karspark, does the matte,
  depth and compositing. Measured: GPU 97 min (planning 36, narration 6, keyframes 25, backgrounds 25, upscales
  5.5), laptop CPU 45 min for isnet-anime mattes and Depth-Anything-V2-Small depth, render 10 min. About 2.5 h
  for 9 min against ~39 h an hour for the LTX pipeline at 1080p.
  - A clean background for parallax is a `flux3-klein` edit with the keyframe as image 1 ("every person and
    creature removed: the same place, the same camera framing..."). Klein kept the framing exactly; use it only
    behind the characters (a dilated, feathered hole) and keep the keyframe everywhere else.
  - Klein's reference leak (above) shows up as the same pose and framing in nearly every shot: the character
    stands centred, facing the camera. Give each shot a framing and pose, and pass a crop of the sheet, not the
    whole sheet.
  - Setting drift: one keyframe of a period story had a modern asphalt road. Name the era and the things that
    must never appear in every prompt.
  - Planning was the slowest single step (one huge JSON in a single pass). Plan in levels and in parallel.
  - Projection for a 1-hour film: ~17 h as run; ~7.5–9 h with chunked planning, matte and depth on the GPU,
    inpainting instead of full background redraws, and ~10 % LTX hero shots. 4K isn't worth it here.
- **2.5D helpers (2026-10-25).** ComfyUI 0.42.4 already ships BiRefNet background removal and Depth Anything 3
  nodes, and spandrel (bundled) loads LaMa, so all three needed no new packages. Checked on the box's CPU on two
  POC keyframes before any GPU run:
  - ToonOut (BiRefNet fine-tuned on anime) kept a chunk of stone wall with the girl on one keyframe and a speck
    on the other; plain BiRefNet was clean on both. BiRefNet only.
  - LaMa fills a character-sized hole with a soft smear. Fine behind a character that sways a few pixels;
    a big reveal needs the klein edit.
  - On the GPU (r15, 2560x1408): matte 1.3 s, depth 0.9 s, LaMa fill with its own matte 2.7 s, against 19 s
    for a klein background redraw. 36 mixed jobs back to back ran at 1.66 s a job, so core's 0.1 s poll leaves
    no idle gap, and klein stayed loaded throughout.
  - The planner (Qwen3.8-27B) sees images, but asked "anything modern in this 1900 village?" it passed two
    keyframes with asphalt roads (one with a kerb and a street lamp, which I had missed too). Asked for the
    ground surface from a list and whether there are painted lines, it caught both and passed the clean one.
    Vision checks need concrete, visible questions.
  - Parallel planning: one 3-shot scene plan with a JSON schema took 31 s; four at once took 40 s (3x the
    throughput on the planner's 4 slots).
  - Weight files carry wrapper prefixes: the TorchScript big-lama keys start with `model.` and the ToonOut
    `.pth` (saved after `torch.compile`) with `_orig_mod.`. `convert-weights.sh` takes `STRIP=<prefix>`.
- **A 10-minute film on the 2.5D stack (core r22 / ComfyUI r15, 2026-10-25).** "The Lantern of the Silent
  Grove": 10 min 28 s at 1080p, 42 scenes, 84 shots, one narrator, made through the Python SDK with a
  `critical` key. GPU 88 min plus a 4.5 min switch to creative, laptop compositing 9.6 min:
  - Planning 4.4 min: bible, then the outline as its own call, then 42 scene plans 4 at a time. Narration
    6.4 min for 603 s of audio (0.64 s per second).
  - Keyframes 47.7 min: 108 klein images (mean 23 s with references) for 84 shots, each checked by the planner.
    22 of the 31 rejections were shots meant to show a place alone where klein drew people anyway; it kept
    doing it on retries (7 shipped like that). Drop that rule or accept those shots and keyframes fall to
    ~40 min.
  - Head-and-shoulders references fixed the layout leak: every shot had its own pose and framing, and Elara and
    the fox stayed on model across all 84. Characters outside the bible (a mentor in bed, an elder) get no
    reference and borrow the heroine's clothes.
  - 22 pose variants (klein edits of the keyframe) 7.1 min, 18 s each; the swap at mid-shot reads as a change
    of expression.
  - Upscale, matte, fill and depth for 102 images (80 keyframes, 22 variants): 9.6 min, 1.5 / 1.3 / 3.0 / 0.9 s
    each. Klein never reloaded.
  - 4 LTX hero shots of ~8 s at 1280x704: 127–190 s each, plus 32–35 s for `esrgan-animevideo` ×1.5 to 1080p.
    The slide toward the crevasse and the petals turning to mist work; a running shot lost the heroine's face
    by the end, and a storm shot barely moved.
  - The planner's failures: a 42-beat outline nested in the bible came back with every beat empty; one scene
    plan looped until core stopped it (resubmitted fine); shots named a character in the prompt but left the
    `characters` list empty (8 of 84; fill it from the names in the text); no shot asked for real action, so
    the hero shots were picked by hand.
  - Vision check: "which of these never-show items appear?" as a list is useless. It echoes the list back
    for any image. Ask one boolean per thing.
  - Projection for 1 hour: ~8.4 h as run, ~7.6 h without the wasted retries. Inside the 9 h target.
- Restart ComfyUI after switching models, because it never evicts them.
- Don't symlink model files into the HF cache. When the cache was cleaned, the default model silently broke.

## TTS

- IndexTTS-2 holds a narrator's timbre while varying emotion (needed 4 aarch64 patches). VoxCPM2 was the best
  voice designer. Fish S2 sounded flat (cloning carries prosody and timbre together). MOSS and
  Qwen3-TTS were tried and not chosen.
- **Telugu TTS is not solved locally (2026-11-22, shelved).** IndicF5 (ElevenLabs-voice clone, ~0% CER) was the
  best heard but not ElevenLabs quality. SPRING_F5 sounded choppy until EMA weights were used and ZWNJ stripped
  (its vocab maps ZWNJ to a space), then still robotic. Svara cloning garbles out-of-distribution voices; removed.
  Indic-Speak has no cloning, and a 35-minute LoRA on the user's narration rated 4/10: the rhythm matched, but its
  SNAC + fine-tuned Vocos decode alone drops a real-voice round trip to CAM++ 0.75 (IndicF5's Vocos: 0.99). Local
  scope is Indian-accent English speech, images, video and animation; weights stay in `~/models` (registry rows).

- **2026-12-16, progress-heavy jobs.** A client waiting on a training job with `/wait?timeout=50`
  hit its 85-second read timeout while the job continued normally. The inner event loop in
  `Service.wait` can reuse the same remaining timeout after each progress event. Check the
  existing job by ID at a quiet interval after a timeout. Reuse the original idempotency key
  if the submission reply itself was lost.

## Process lessons (why the box became unreadable)

- Three install methods (upstream installer to system units, hand-made user units, ad-hoc scripts) ended
  up on top of each other, plus three switch scripts that each knew part of the picture.
- Unit names drifted from what they ran (`vllm-122b` served the 27B).
- Loose files in `~`, `*.bak` copies instead of version control, and experiments that services depended on.
- The fix is [standard.md](standard.md): one repo, one layout, one registry.
- Anything holding the Docker socket can kill a live model. On 2026-10-23 a "harmless" karspark-core smoke
  run (an empty mode, another port) stopped Flash-Next: the image predated a fix, and core's adopt step
  stopped a same-named container that llama-swap had started. Core now adopts only containers carrying its
  `karspark.recipe` label. Before running a container manager on the box, build it from the current tree
  and prove the dangerous path read-only first.
- **2026-10-23, the first live creative run.** After about 30 min of back-to-back GPU jobs (96% use,
  83–89 °C, 70–85 W), the box **powered off hard** at 16:04:46. No log, panic, OOM or Xid; memory was
  84 of 121 GiB. It matches public reports of GB10 units powering off under sustained load, on this kernel
  and driver. The support case is closed (2026-10-25); its folder and 1 s telemetry logger were removed.
  The clock cap and core's thermal guard are the fix. If it happens again, note the time; core's
  `resource_samples` (10 s) in `~/data/logs.db` hold the temperatures and power before it.
- **Desktop software updates break GPU containers until the CDI spec is regenerated.** An update moved
  `libnvidia-egl-wayland` from 1.1.21 to 1.1.23 while the box was up. `/var/run/cdi/nvidia.yaml` still
  listed the old file, so every new `--gpus` container failed with "failed to fulfil mount request".
  Engines that were already running kept working. The fix is
  `sudo systemctl start nvidia-cdi-refresh.service` (or a reboot).

## Two-mode migration review (2026-11-09)

- Independent whole-box telemetry cannot prove a combined resident profile safe. Fish/ComfyUI
  60/50 GiB budgets need combined workload measurements behind the deployment validation flag. Measure startup, cached
  residency and activation peaks; container memory caps alone do not prove CUDA memory accounting.
- A worker connection failure or forced cancel must not free the global media slot before the backend
  is confirmed stopped. A second engine could otherwise execute while the first still owns the GPU.
- Reattach an adopted running job before calling ComfyUI /v1/free. Cache state is unknown after a core
  restart, but freeing it blindly while its detached job is executing can destroy live work.
- Text aliases need the same authorisation as explicit model names on every front door. Retiring a mode
  must also retire demand/advertisement, handle durable jobs and preserve keys without granting privileges.
- Fish cannot pause inside a chunk. Its reference cache must not grow unbounded with unrelated projects;
  r11 disabled that cache and fsyncs completed output/results. Triton 3.4 previously failed on
  SM121a; keep the pinned tested runtime rather than substituting dependency versions.

- **2026-11-09, content validation OOM (about 15:36 IST).** A 176-second FP32 Fish reference with
  LTX weights cached reached 120.16 GiB of 121.69 GiB whole-box memory. Fish exhausted CUDA memory,
  core was OOM-killed and ComfyUI was affected. An automatic retry after losing the video cache was
  not a pass. Core r31/r32 now verifies idle Comfy eviction and waits for 60 GiB available before
  fresh Fish work. Fish r12/r13 releases transient CUDA allocations before publishing completion;
  reference caching is off and reference duration is capped at 180 seconds. The corrected long-reference
  tests stayed below 97 GiB. Exact sizes/results and final image verification are in content-validation.md.
- The first r31 preflight correctly refused a run when old Fish scratch allocations left only ~55 GiB
  available. Failing before inference is safer than treating an asynchronous `/free` response as memory.
- **Thermal pause must advance the checkpoint.** The first layered-image validation repeated a sampler
  step 36 times and reached 92–94 C. Comfy r16 saves the updated latent and next step after completing
  each step, preserving seeded random draws. CPU comparisons cover Euler and both ancestral variants.
  The corrected layered run completed, but still reached 94.6 C and incurred long cooling waits. Keep
  the 2200 MHz clock cap and thermal guard; the test does not prove hours of sustained load safe.
- **Pause/cancel can arrive before inference exists.** A live Fish pause during memory preparation
  received “not running”, then the chunk started and succeeded. Core r32 withdraws preparation on stop
  commands, retries commands that race `/run`, and lets cancellation supersede an acknowledged pause.
  A backend 409 does not acknowledge a stop. Regression tests cover these timing windows.
