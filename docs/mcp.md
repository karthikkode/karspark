# The `karspark` MCP server

Streamable HTTP at **`http://100.101.249.74:8080/mcp`**, with the same keys as the HTTP API. Your key sets
your tier, so the same priorities, limits and ownership apply. Every tool call appears in the request log
with its tool name. The server sends usage guidance on connect; the full playbook is
[agents.md](agents.md).

## Connect

**Claude Code**

```bash
claude mcp add --transport http karspark http://100.101.249.74:8080/mcp --header "Authorization: Bearer $KARSPARK_API_KEY"
```

**opencode** (`~/.config/opencode/opencode.jsonc`)

```jsonc
"mcp": {
  "karspark": {
    "type": "remote",
    "url": "http://100.101.249.74:8080/mcp",
    "headers": { "Authorization": "Bearer {env:KARSPARK_API_KEY}" }
  }
}
```

Any other client: Streamable HTTP, header `Authorization: Bearer <key>`.

## Tools

**Generation.** Media tools wait up to `wait_s` (default 50, max 55). A finished image comes back as a preview
image (at most 768 px, JPEG or PNG with alpha, under 600 KB in total so one reply stays below the 1 MB SSE
event limit of MCP clients) plus the job, whose `outputs[].url` is the full-size file. Anything still running comes back as the job with `eta_s`; carry on
with `wait_job`.

Files from finished jobs expire after 48 hours by default. On an expired job, `wait_job` returns the
job history and its `artifacts_expired_at` timestamp.

HTTP streaming clients on Core r54 get an error after 30 minutes waiting for a text slot or
30 minutes without model output. Use `generate_text(as_job=true)` for work that must survive a disconnect.

| tool | defaults |
|---|---|
| `generate_text(prompt, system?, max_tokens?, reasoning_effort?, temperature?, model="text", images?, json_schema?, priority?, as_job=false, wait_s=50, idempotency_key?)` | owner-authorised DeepSeek V4.1 Flash on Mia TensorFold, with four slots sharing 1,048,576 tokens and a default output limit of 131,072. Returns `{text, reasoning, usage}`. Core adds no output cap unless you pass `max_tokens`. Allows 30 minutes each for queue wait and generation. `as_job=true` runs it as a text job instead (pausable, subject to running-time limit, answer in `outputs[0].text`). `json_schema` (a JSON Schema object): the answer is JSON matching it, enforced while decoding. `images` (file_id/base64): the owner-authorised DeepSeek V4.1 Flash sees them |
| `generate_image(prompt, size?, reference_images?, loras?, steps?, seed?, turbo=true, model?, priority?, wait_s=50)` | FLUX.2 + Turbo LoRA, 12 steps; `model="flux3-klein"` is ~3.5x faster (references leak into every image; no "painterly"/"watercolor"/"texture" in prompts) |
| `split_layers(image, layers=4, prompt?, resolution?, seed?, priority?, wait_s=50)` | Qwen-Image-Layered |
| `upscale_image(image, model="seedvr2-7b", scale=2, prompt?, loras?, priority?, wait_s=50)` | also `seedvr2-7b-sharp`, `seedvr2-3b`, `flux2-refine`, `esrgan-anime` |
| `remove_background(image, priority?, wait_s=50)` | BiRefNet: two files, `mask` (white = subject) and `cutout` (RGBA). The character layer for 2.5D |
| `estimate_depth(image, resolution=1008, priority?, wait_s=50)` | Depth Anything 3 mono-large: `depth` (near = white, sky at the far end) and `sky` (white = sky), at the input size |
| `inpaint_image(image, mask?, auto_mask?, grow=16, priority?, wait_s=50)` | LaMa: fills `mask` (white = fill), or `auto_mask="foreground"` removes the subject in one job (the clean background behind the characters). Soft on big holes; a `flux3-klein` edit fills big reveals better |
| `generate_video(prompt, first_frame?, last_frame?, duration=5, size="1280x720", fps=24, audio="none", seed?, priority?, wait_s=50)` | LTX-2.5; the frames choose t2v, i2v or first-to-last; `audio="sfx"` for sound effects only |
| `compose_studio_video(video, background, grade="neutral", lighting_match="auto", background_scale=1, priority?, idempotency_key?, wait_s=50)` | Supply a camera clip and a still background as file IDs. Returns `studio.mp4` with the recorded person and audio. Automatic matching adjusts the person’s exposure and colour. Use `lighting_match="off"` to skip it. Increase `background_scale` up to 2 to enlarge the background. Final grades are `neutral`, `warm` and `cool`. See the [studio recipe](../recipes/rvm-mobilenetv3/README.md). |
| `generate_talking_video(prompt, audio, image?, last_frame?, video?, speaker?, size="576x1024", fps=24, audio_start?, duration?, seed?, priority?, wait_s=50)` | LTX-2.5 driven by an uploaded audio `file_id`: the face follows the speech (laughs and gasps too), and the MP4 carries that audio. `image` (+ `last_frame`) generates from a keyframe; `video` re-syncs an existing clip (re-rendered between its first frame and its frame at the end of the audio). Length follows the audio, at most 20 s. One track drives the whole shot: say who speaks in `prompt`/`speaker` |
| `upscale_video(video, model="seedvr2-3b", scale=2, priority?, wait_s=50)` | SeedVR2 (`seedvr2-7b` for hero shots); `esrgan-anime` for anime: clean lines, fast, `scale=3` takes 720p to 4K (clips under ~8 s); `esrgan-animevideo` ~10x faster, softer |
| `generate_speech(text, voice?, model?, voice_text?, voice_description?, lang?, pause_ms?, seed?, priority?, wait_s=50)` | IndexTTS-2.5 defaults to `narrator-male`, `EN`, and 600 ms paragraph pauses. Fish Drama 3 clones from a file ID and transcript or designs a voice. |
| `generate_music(prompt, duration=25, seed=0, bpm?, keyscale?, model?, abc_score?, priority?, idempotency_key?, wait_s=50)` | The default [ACE-Step](../recipes/acestep-v15-xl-base/README.md) accepts 10–30 second cues. Choose [`model="ace-music-v1-flash"`](../recipes/ace-music-v1-flash/README.md) for a 10–60 second target and optional inline `abc_score` (1–8,000 characters). Collect `music.wav` and `receipt.json`. Use the rendered length of Flash’s 48 kHz stereo PCM24 file. |
| `transcribe_audio(audio, language, priority?, idempotency_key?, wait_s=50)` | Indic-Transcribe Core accepts `en` for English, `te` for Telugu/mixed English or `hi` for Hindi/mixed English. Raw transcript and quality metadata; source windows are not word timestamps. See [transcription.md](transcription.md) |
| `check_speaker_similarity(reference, takes, labels?, window_s=3, hop_s=1.5, priority?, idempotency_key?, wait_s=50)` | ECAPA-TDNN (VoxCeleb): cosine similarity of each take to the reference voice, whole take and sliding windows; the reply inlines per-take `score`/`min_segment_score` when they fit. Uncalibrated: compare sibling takes. See [speaker-similarity.md](speaker-similarity.md) |
| every generation tool | also takes `idempotency_key`: a repeated call returns the same job |
| `upload_file(name, data_base64)` | returns a `file_id` to pass as any image, video or audio input |

**Job control** (your own jobs; owner keys: any job)

`get_job(job_id)` · `wait_job(job_id, timeout_s=50)` · `pause_job(job_id)` · `resume_job(job_id)` ·
`cancel_job(job_id)` · `set_priority(job_id, priority)` · `request_mode(mode, hold_minutes?)` (content/text; owner can skip grace, other keys wait out the text hold)


**Observability**

| tool | returns |
|---|---|
| `status()` | mode (since, hold, pending requests), engines and loaded model family, memory/GPU, running jobs and text streams, queue depth by engine and priority |
| `list_jobs(state?, type?, mine=true, limit=20)` | jobs with priority, progress (stage, step x/y), `eta_s` |
| `queue(engine?)` | the order the scheduler will run waiting work in, and why |
| `job_events(job_id)` | a job's timeline |
| `list_models()` | callable models, their capabilities and modes, whether they are loaded, and defaults |
| `usage(since?)` | your requests, tokens and jobs (owner: per project) |
| `recent_requests(limit=20, project?, model?)` | owner only: the latest request log rows |

## Resources

| uri | content |
|---|---|
| `karspark://status` | live status, other projects anonymised |
| `karspark://queue` | the dispatch order, anonymised |
| `karspark://jobs/{job_id}` | one of your jobs |

Clients that listen (`subscriptions/listen`) get `resource updated` notifications when jobs change state
and when the status changes (coalesced to at most one a second).

## A typical agent loop

1. Plan the shots with your own model. Submit independent ready work early, using `submit_batch` where useful.
2. `upload_file` for the character sheet → `generate_image(prompt, reference_images=[file_id])`.
3. For parallax: `remove_background`, `estimate_depth` and `inpaint_image(auto_mask="foreground")` on the
   image (or `split_layers` for Qwen-Image-Layered's RGBA layers); `upscale_image(..., model="flux2-refine")` for finals.
4. `generate_video(prompt, first_frame=<start>, last_frame=<end>)`, which returns a job, then `wait_job` until done.
5. Need the GPU for something urgent? `pause_job` the video, and `resume_job` later. Nothing is lost.


## Two-mode contract

Text is default. Content shares one media slot between Fish and ComfyUI. Core owns scheduling and family batching.
Project agents should plan with their own model; `generate_text`, including `as_job=true`, requires
owner/coding permission. `text` always resolves to DeepSeek V4.1 Flash. An authorised text request starts a
five-minute grace; queued media resumes after the text session and 30-minute hold. Idle content returns to text after 30 minutes. `status` reports
`text_grace`, holds, errors and thermal state. See [modes.md](modes.md).

`submit_batch(jobs=[...], idempotency_key="plan-v1")` accepts 1..100 independent single-job bodies, within
your remaining tier quota. It returns `object=list`, `data=[jobs...]` in input order. Keep the batch key
and the payload identical on retries; changed payload gets 409. Per-item keys are supported; duplicate
item keys are rejected. Publication is atomic. Submit dependent stages after their input outputs exist.

For the [owner-only IndicF5 pilot](../recipes/indicf5/README.md), use `submit_batch` with a
single `voice_lora` job. Use `POST /v1/files` through core to upload the private manifest and any
missing WAVs. Reuse their file IDs. `list_models` shows `indicf5-lora` with `owner_only` and
`validation_only`. Coding permission alone does not grant access.

```json
{
  "jobs": [{
    "type": "voice_lora",
    "manifest": "file_1111111111111111",
    "clips": ["file_2222222222222222", "file_3333333333333333"],
    "seed": 24
  }],
  "idempotency_key": "voice-pilot-train-v1"
}
```

Replace the IDs with the real uploads in manifest order. Collect `report.json` and WAV links with
`wait_job`. For a later audition, prepare a manifest with the completed training job ID and selected
epoch. Pass one reference file ID in `clips`, reuse the original `seed` and supply a new batch key.
See the [job contract](api.md#owner-only-voice-pilot-voice_lora).

Generation tools still accept individual submissions and `wait_s`; collect with `wait_job` rather than
resubmitting. Job/queue views include `required_mode`, `engine`, `family`, `waiting_for` (code/message),
and nullable `eta_s`. Core groups work across all projects, so manual model/mode ordering is unnecessary.

`generate_speech(model="fish-drama-3", text="...", voice=<file_id>, voice_text="...")` runs a short cloned
chunk (text 1..700 characters, transcript up to 4000); IndexTTS remains the default.
Consecutive Fish chunks with the same recording and transcript can reuse encoding and prompt prefill.
`generate_speech(model="fish-drama-3", text="...", voice_description="young American woman, mid-20s, warm")`
designs a voice with no recording (description optional, up to 500 characters). The voice varies with
seed and wording, so keep one 20–30 s clip per character and clone later lines from it. Fish finishes the
chunk before yielding. Coldcall/realtime and dedicated native-audio audit modes are inactive.

Upload a narration reference once and submit all ready Fish chunks together with `submit_batch`.
Fish can decode four at a time when the jobs share the same key, effective priority, reference file ID,
exact transcript, encoder and sampler settings. Smaller groups run one at a time. The seed remains
per job, but the waveform can depend on batch peers. Outputs and pause/cancel stay separate.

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
