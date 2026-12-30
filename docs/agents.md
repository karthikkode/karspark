# Using karspark from an agent

karspark is the owner's DGX Spark behind one API: `http://100.101.249.74:8080`. Use your project's key.
Core owns scheduling, family batching, mode transitions and thermal holds. **Submit work; do not
coordinate GPU ownership or ask other agents to switch modes.** See [integrating.md](integrating.md) for
the contract, [api.md](api.md) for HTTP, [mcp.md](mcp.md) for tools.

## Active modes and text access

- **Kardata is the configured default. In content mode,** Fish Drama 3 and ComfyUI stay resident. Images, narration, music, LTX-2.5 video,
  layers, upscaling, background removal, depth and inpainting use one shared GPU slot.
- **Text is for the owner:** `text` and `deepseek-v4.1-flash` both select DeepSeek V4.1 Flash and require an owner/coding
  permission. Ordinary project keys receive 403. Plan and inspect results with your own model.
  The [Mia recipe](../recipes/deepseek-v4.1-flash/README.md) shares 1,048,576 tokens across four
  requests, including reasoning and output. Leave room for generation (default limit 131,072).
  Use Chat Completions or Anthropic Messages. Verify the deployed model with GET /v1/models.
  From Core r54, HTTP streams time out after 30 minutes waiting for a slot or 30 minutes without
  model output. Use a text job when the work needs to survive a client disconnect.
- An authorised text request gives content five minutes to continue, then core pauses ComfyUI at a safe
  boundary or finishes Fish's chunk and switches. Content jobs wait during text and resume automatically
  after the 30-minute text idle hold. Without media demand, core returns to Kardata after the hold.
  Content returns to Kardata after 30 idle minutes. An owner may explicitly change modes sooner.

See [registry.md](registry.md) for the deployed versions and [content-validation.md](content-validation.md)
for measured workloads, transition timings and limits.
Once the [Nano candidate](../recipes/mistral-5-nano/README.md) is deployed and `kardata` is active,
use explicit model `mistral-5-nano` with an owner or coding-authorised key. Its 32 slots share one KV
cache. The 1,048,576-token request limit includes input, reasoning and output.
The `text` alias still addresses DeepSeek, which waits until the owner leaves Kardata mode.
The coldcall, planner, and audio-audit routes are retired.

## Submit and collect

1. Submit every **ready independent** job early. Prefer MCP `submit_batch` or `POST /v1/jobs/batch`.
   Each batch accepts at most 100 items and must fit your tier's remaining open-job quota (standard 50,
   critical 200, batch/owner 1000). Split larger workloads within that quota.
2. Keep a batch `idempotency_key` and per-item keys. An identical batch retry returns the same IDs; a
   changed payload with the same batch key returns 409. After a dropped call without a key, inspect your
   jobs before resubmitting. Single-job tools remain supported and are scheduled efficiently too.
3. Upload references once and reuse file IDs. For dependent stages, collect the needed outputs, then
   submit the next ready stage. A batch is not a dependency graph and cannot reference future outputs.
4. Collect with `wait_job`, a webhook or SSE. Do not poll tightly or submit replacements for slow jobs.
   Save output files within 48 hours of completion. Once the hourly cleanup runs, job history shows
   `artifacts_expired_at` and file URLs expire.
5. Read `waiting_for` and `eta_s` when explaining a wait. ETA may be null when a duration/load/thermal
   delay or text session is unknown. That does not mean the job was rejected or needs another submit.

Core groups compatible work across projects, with priority, aging and fair share. You do not need to
order all images before speech or manually choose a swap. Family batching has bounded waiting windows;
the owner's text session takes precedence. One project cannot hold an endless family batch by adding work.

## Tools and inputs

| work | MCP tool / model |
|---|---|
| images | `generate_image`: `flux2-dev` default; `flux3-klein` is faster for iterations |
| narration | `generate_speech`: `indextts-2.5` default, `fish-drama-3` for cloning or described voices |
| instrumental music | `generate_music` defaults to [ACE-Step](../recipes/acestep-v15-xl-base/README.md) for 10–30 s. Set [`model="ace-music-v1-flash"`](../recipes/ace-music-v1-flash/README.md) for a 10–60 s target and optional inline `abc_score` (1–8,000 characters). Both require a prompt (1–1,500 characters) and accept `duration` (default 25), `bpm` (30–300), `keyscale` and `seed` (default 0). Save `music.wav` and `receipt.json`. |
| transcription | `transcribe_audio`: `indic-transcribe-core`, requires `language=en` (English), `te` (Telugu/mixed English) or `hi` (Hindi/mixed English) |
| owner-only voice pilot | Use `submit_batch` with one [`voice_lora` job](../recipes/indicf5/README.md) for `indicf5-lora`. Supply a private `manifest` file ID, ordered `clips` file IDs and a fixed `seed`. Training and audition both require the owner tier. |
| voice-clone QA | `check_speaker_similarity`: `ecapa-voxceleb`; one `reference` file ID + 1–500 `takes` (+ `labels`); whole-take and ~3 s window cosine scores. See [speaker-similarity.md](speaker-similarity.md) |
| video | `generate_video`: `ltx-2.5`; no frames = t2v, first frame = i2v, first + last = transition |
| studio video | `compose_studio_video` uses `rvm-mobilenetv3` to composite a recorded person over an uploaded background image. Supply `video` and `background` file IDs. `lighting_match="auto"` adjusts foreground exposure and colour. Use `"off"` to skip matching. `background_scale` (1–2, default 1) enlarges the scenery around its centre. The MP4 uses the recorded performance and audio. |
| talking video | `generate_talking_video`: `ltx-2.5` with an uploaded speech file; keyframe (+ last frame) or an existing clip to re-sync; the face follows the audio and the MP4 carries it |
| layers | `split_layers`: `qwen-image-layered` |
| upscale | `upscale_image`, `upscale_video`: SeedVR2, ESRGAN or FLUX refine where supported |
| helpers | `remove_background` (BiRefNet), `estimate_depth` (DA3), `inpaint_image` (LaMa) |

Fish requires `text` (1–700 characters per chunk) and either an uploaded voice recording's file ID (at most 180 seconds)
with its exact `voice_text` transcript (up to 4,000 characters), or no voice at all. Without a voice,
optional `voice_description` (up to 500 characters, e.g. "young American woman, mid-20s, warm, playful")
designs a new voice. A designed voice is not stable across seeds or wordings: for a recurring character,
render one 20–30 s clip, keep its file ID and exact text, and clone every later line from it. Inline
tags such as `[whisper]` or `[laughs]` work in either mode. Consecutive chunks using the same voice
and transcript can reuse reference encoding and prompt prefill. For a narration run, upload the voice
once and submit all ready chunks together with `submit_batch` or `POST /v1/jobs/batch`. Fish can decode
four compatible chunks at once when they share the same file ID, exact transcript, encoder and sampling
settings, key and effective priority. Smaller groups run one at a time. Seed and sampling controls are optional. Fish
finishes each chunk before yielding; there is no mid-chunk pause guarantee. IndexTTS retains its built-in
`narrator-male` voice and existing cloning parameters. Videos are silent by default; `audio="sfx"` adds
sound effects, never a narrator. Mix narration externally.

For dialogue on screen, render the line first, then `generate_talking_video` with the
keyframe and that WAV: the mouth is generated from the audio, so don't place lines on a silent clip by
measuring mouth motion. The clip is as long as the audio (≤20 s; cut with `audio_start`/`duration`), and
its MP4 carries the uploaded audio. One audio track drives the whole shot and LTX does not bind it to one
face, so name the speaker in `prompt` and `speaker` ("the bearded man on the right") and check that the
listener's mouth stays shut. A two-shot needs 704x1280: at 576x1024 the named speaker barely moved. The
prompt sets how big a laugh is; the audio only times it. To put a line on an existing silent clip, pass
`video` + audio: the shot is re-rendered between the clip's first frame and its frame at the end of the
audio, so framing and endpoints match while the mouth follows the new audio. Sync varies by seed, so
render two or three and pick. A clip takes 35-60 s warm
(about 2 min with a model load).

Transcription returns raw text plus `transcript.json` with quality flags and source windows. English
requests produce Latin-script English. Mixed speech may render English words in Telugu script for
`te` or Devanagari for `hi`.
Inspect names, numbers, omissions and flags before downstream edits. Windows are not word alignment;
`quality.status=unreviewed` is not calibrated confidence. When transcription is marked `validation_only`,
project keys receive 503. See [transcription.md](transcription.md) for the contract and validation limits.

Most inputs accept file IDs, karspark file URLs or base64. The IndicF5 pilot requires uploaded file
IDs only. Its model listing identifies `owner_only` and `validation_only`. Other tiers receive 403,
including keys with coding permission. Keep labels in the uploaded manifest, leave held-out recordings
out of training and run the audition only after selecting a checkpoint. Check [the registry](registry.md)
for rollout status before submitting. One measured 1,660-update run took 23 min 18 s including probes.

External URLs are never downloaded. Download job outputs within the default 48 hours after completion.
Standalone uploads follow the key tier’s retention period.
Use `status`, `queue`, `get_job`, `list_jobs`, `job_events`, `list_models` and `usage` to inspect work.

## Practical quality and cost guidance

- Owner-only IndicF5 training averaged 0.79 seconds per update over 1,660 updates on 2026-12-16.
  Checkpoints and sample generation add time. See [measurement limits](content-validation.md#indicf5-training-on-2026-12-16).

- Flash music writes 48 kHz stereo PCM24. Read `duration` in the receipt for the actual length and
  align accents in the editor. A pause discards intermediate work and resume starts from the saved
  seed. With Fish resident, four 38.4 s cues took 87.44–96.34 s per worker on GB10.
  Peak PyTorch CUDA allocation was 4.75 GiB. Allow 30 GiB of available host memory for admission.
  Check mono compatibility and phrase timing before publishing a mix.
- ACE-Step generated one 25 s instrumental cue in 80.51 s of job run time. Collect the stem and place any required accents on the timeline. [Trial evidence](../recipes/acestep-v15-xl-base/README.md#narrated-scene-trial-on-december-12-2026).

- Draft small, fix seeds while adjusting prompts, and upscale only approved outputs. Prefer still-image
  animation for shots needing only camera motion/parallax; use LTX for actual action.
- Klein copies reference composition and may add its subject to an empty establishing shot. Attach a
  character reference only when that character belongs in the shot. A head-and-shoulders bust avoids
  carrying a full sheet's pose into every frame.
- For clean anime, use “smooth flat cel colours, crisp line art, no grain, no paper texture”; Klein takes
  “painterly”, “watercolor” and “texture” literally. Verify outputs with your own model/user review.
- Reuse an image output for upscale, matte, depth and fill. `inpaint_image(auto_mask="foreground")`
  supplies the clean background for parallax; big reveals may need a Klein edit instead of LaMa.
- The r25 studio worker rendered 48 frames at 512 × 512 in 3.50 s through core on the Spark. Quality and
  throughput for longer phone recordings depend on the footage. [Studio release check](../recipes/rvm-mobilenetv3/README.md#live-gpu-check)
- Measured content workloads: Klein 512²/4 steps ~11 s, helpers at 2048² ~2–4 s, LTX
  1280×704/5 s with SFX ~126 s, Fish 700 characters with a 176-second FP32 reference ~103 s,
  speaker similarity ~2.4 s for 3 takes and ~40 s for 435 takes (2.2 h of audio) in one job.
  Fish r21 finished four 26–29 s takes from one 84-second BF16 reference in 73.36 s after LTX
  cache eviction. Individual jobs can still use the single-lane cache.
  Load/cooling waits are additional. See [content-validation.md](content-validation.md) for exact
  runtimes, memory peaks, tested sizes and limitations before estimating a project.
- In the [December Flash-Next trial](../recipes/qwen3.8-flash/bench/2026-12-03-hibana-paired/SUMMARY.md),
  Salient decoded at a median 58.4 tok/s on one greedy client. The trial includes raw Hibana results
  using the same prompts and settings.
- The Hibana NVFP4 text recipe with abliteration decoded at a median of 103.6 tok/s (97.6–106.1)
  on six single-session max-reasoning coding requests. Eight simultaneous short chats passed the
  smoke check. [Small-batch NVFP4 trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-nvfp4-small-moe/SUMMARY.md)
- In the [262K Hibana NVFP4 trial](../recipes/qwen3.8-flash/bench/2026-12-04-hibana-262k/SUMMARY.md),
  a fresh 236K prompt took about 84 s to first token and an append-only follow-up took 0.63 s. Keep
  prior messages intact to reuse their cached prefix. Plan for two near-full active sessions or four
  at half context, with fewer active sessions for higher per-session decode speed.

## Errors and pauses

- 400: fix the named parameter; an atomic batch error identifies `jobs[index]` and publishes none of its
  new jobs. 401/403: fix credentials/permissions; do not retry unchanged.
- 409: inspect job state, or change the batch key when intentionally changing a batch payload.
- 429: respect `Retry-After` where present and the open-job quota; collect existing work before adding more.
- 502/503: check engine status. Core exposes failed loads instead of indefinitely reloading; the owner may
  need to explicitly recover a mode. Retry submissions with the same idempotency key.
- A queued/system-paused job resumes automatically. A user-paused job needs `resume_job`. Cancellation is
  confirmed only when the backend stops; Fish may finish its chunk first.
- A thermal hold means the box is cooling. Wait; do not bypass it. Unknown ETA is expected during cooling.

## Suggested project instruction

```text
Use karspark only for media with this project's key; do planning with your own model.
Submit ready independent jobs early (submit_batch where useful), reuse file IDs, and retain idempotency
keys. Core owns ordering, batching and mode switches. Collect with wait_job/webhooks; do not tight-poll
or duplicate slow work. Explain waiting_for and eta_s, which may be unknown. Text mode is owner-controlled;
content resumes automatically. Use LTX-2.5 for video and Fish explicitly for reference-conditioned or described-voice chunks.
For Fish, upload the reference once and submit ready narration chunks together with the same transcript
and sampling settings. Core can decode four compatible jobs at a time, taking turns with ComfyUI.
A seeded take can change with batch peers; listen and choose takes by their output, not the seed alone.
```

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.

ComfyUI r34 also supports owner-only `indic-speak-lora` auditions with paired Vocos and SNAC outputs. See [sampler profiles](../recipes/speech-adapters/README.md#indic-speak-sampler-comparison).

### Eight-pass speech experiments

ComfyUI r35 supports optional manifest field `experiment` for owner-only Indic-Speak and Svara
training and audition. Select `attention32` for attention at rank 32 and peak LR 0.0001, or
`expanded64` for rank 64 attention plus gate, up and down projections at peak LR 0.00005.
Both save eight epoch checkpoints and read probes at epochs 2, 4, 6 and 8. The default
four-pass training schedule is unchanged. Match the experiment and seed for audition.
Svara uses only the SNAC decoder. Combined memory validation remains pending.

In ComfyUI r36, owner-only Indic-Speak audition manifests accept optional numeric
`strength` from 0 to 1.25. The default 1 preserves the trained adapter. Zero bypasses
its contribution and values above 1 amplify it. The worker scales each projection's
LoRA residual once and records the setting in report.json. Stored weights stay unchanged.
