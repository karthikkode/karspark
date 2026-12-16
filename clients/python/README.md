# karspark-client (Python)

A thin client for karspark. [docs/integrating.md](../../docs/integrating.md) is the contract; this wraps it.
One dependency (`httpx`), Python ≥ 3.10.

```bash
pip install ./clients/python          # from a checkout of this repo
export KARSPARK_API_KEY=...           # your project's key (never commit it)
export KARSPARK_BASE_URL=http://100.101.249.74:8080   # optional; this is the default
```

```python
from karspark_client import Karspark

ks = Karspark()

# Plan with your own model. Local text is owner/coding-only and may wait through grace + model load.

# images (FLUX.2, Turbo LoRA, 12 steps); inputs may be local paths, bytes, file_ids or karspark URLs
sheet = ks.upload("character.png")                       # upload once, reuse the file_id
img = ks.image("the keeper on the gallery at dusk", size="1216x832", reference_images=[sheet]).wait()
img.save("shots/")                                       # -> shots/<output name>.png

layers = ks.layers(img.outputs[0]["url"], layers=4).wait()
final = ks.upscale_image(img.outputs[0]["url"], model="flux2-refine").wait()

# video (LTX-2.5): no frames = text-to-video, first_frame = image-to-video, both = first-to-last.
# Silent by default; audio="sfx" adds sound effects only.
vid = ks.video("slow push-in, waves crash below", first_frame="start.png", last_frame="end.png", duration=6)
print(vid)                                               # <Job job_... video queued P2>
vid.wait().save("clip.mp4")

# Match a recorded person to a studio background. A 1.15× crop enlarges furniture in the frame.
ks.studio_video("camera.mp4", "studio.png", background_scale=1.15).wait().save("studio.mp4")
# Defaults: lighting_match="auto", background_scale=1, grade="neutral". Use lighting_match="off" to skip matching.

# talking video (LTX-2.5 + a speech file): the face follows the audio, and the MP4 carries it.
# Length = the audio (<= 20 s). Name the speaker: one track drives the whole shot.
talk = ks.talking_video("close-up, he answers softly", "line.wav", image="keyframe.png",
                        speaker="the bearded man", size="576x1024")
talk.wait().save("talk.mp4")
# re-sync an existing clip instead: ks.talking_video(prompt, "line.wav", video="clip.mp4")
```

## Job control

```python
job = ks.video("...", priority=3, webhook="https://my.app/hooks/ks", idempotency_key="shot-12-v1")
job.pause()          # stops at the next step; progress is kept on disk
job.resume()         # continues from there (same seed, same result)
job.set_priority(1)  # capped by your tier
job.cancel()
job.refresh(); job.state, job.progress, job.eta_s, job.events()
ks.jobs(state="queued,running"); ks.cancel_jobs(state="queued", type="image")
```

`wait()` long-polls, waits through system pauses (preemption, mode switches), returns early if someone
pauses the job, and raises `JobFailed` if it fails or is cancelled (`raise_on_failure=False` to inspect).

Owner-authorised long text you might want to pause: `ks.text_job("write chapter 3 ...").wait().text`.

To score a narrated scene, request an instrumental and save both outputs to a directory.

```python
cue = ks.music("Sparse piano and a quiet bass pulse for a science documentary",
               duration=25, bpm=72, keyscale="D minor", seed=24)
cue.wait().save("scene-01/music/")  # music.wav and receipt.json
```

The default [ACE-Step](../../recipes/acestep-v15-xl-base/README.md) accepts 10–30 seconds. Set
`model="ace-music-v1-flash"` for a 10–60 second target and optional inline ABC notation.

```python
cue = ks.music("Instrumental strings with a soft piano motif", model="ace-music-v1-flash",
               duration=35, bpm=100, keyscale="D minor", seed=24,
               abc_score="X:1\nM:4/4\nL:1/4\nK:Dm\nD F A2 | G F E2 | D E F A | G E D2 |]")
cue.wait().save("scene-02/music/")
```

Both accept a 1–1,500 character prompt, default to 25 seconds and allow an integer tempo of 30–300 BPM.
[Flash](../../recipes/ace-music-v1-flash/README.md) accepts 1–8,000 characters of ABC notation with a
`K:` header and at least one complete bar. It restarts from the original seed after a pause.
For editing, use the actual `duration` of the 48 kHz stereo PCM24 WAV reported in `receipt.json`.

English/Telugu recorded-audio transcription runs in content mode:

```python
job = ks.transcribe("recording.wav", language="te").wait()  # en: English; te: Telugu/mixed English
print(job.text)
print(job.transcript["quality"])  # raw output remains unreviewed; inspect flags/names/numbers
job.save("transcript-output")     # transcript.txt and transcript.json
```

`language` is required. Telugu/mixed output may render English words in Telugu script; English-only
requests produce Latin-script English. Paths/bytes upload automatically, including transcription
items in batches. Source windows are not word timestamps. See [the guide](../../docs/transcription.md).

Voice-clone QA: does each take still sound like the reference speaker?

```python
job = ks.speaker_similarity("reference.wav", ["c1-08-s11.wav", "c1-08-s23.wav", "c1-08-s37.wav"],
                            labels=["c1-08-s11", "c1-08-s23", "c1-08-s37"]).wait()
for take in job.speaker_scores["takes"]:
    print(take["label"], take["score"], take["min_segment_score"])   # uncalibrated cosine; compare siblings
```

See [the guide](../../docs/speaker-similarity.md) for windows, thresholds and validation.

## Owner-only IndicF5 pilot

`ks.voice_lora(manifest, clips, *, seed=None, **kw)` accepts an uploaded JSON manifest file ID
and ordered audio file IDs. Use the [IndicF5 recipe](../../recipes/indicf5/README.md) to prepare
the manifest. The owner key is required for both training and audition.

```python
import json
from pathlib import Path

clip_ids = json.loads(Path("file-ids.json").read_text())  # previously uploaded WAVs in manifest order
manifest = ks.upload("train.json")
job = ks.voice_lora(manifest, clip_ids, seed=24, idempotency_key="voice-pilot-train-v1")
print(job.id)
job.wait()
if job.state == "succeeded":
    job.save("voice-pilot/train/")
```

Preserve the job ID and seed. For a later audition, prepare a new manifest naming the completed
training job and selected epoch. Pass one reference file ID in `clips`, reuse the seed and give
the new job its own idempotency key. Save `report.json` and the paired WAVs before job outputs
expire. The adapter stays in the Spark model store. See the [API contract](../../docs/api.md#owner-only-voice-pilot-voice_lora).

## The box

`ks.status()`, `ks.queue()`, `ks.models()`, `ks.mode()`, `ks.request_mode("content", hold_minutes=60)`,
`ks.usage()`.

## Errors and retries

Errors raise `KarsparkError` (`.status`, `.message`, `.body`). Connection drops and `429`/`502`/`503` are
retried with backoff (honouring `Retry-After`), `retries=5` by default. Every job submission sends an
`Idempotency-Key` (random unless you pass one), so a retried submit never makes a duplicate. Pass your own
`idempotency_key` to make a submission safe across process restarts too.

Tested against the real app with fake engines: `core/tests/test_client.py`.

## Batches and waiting

```python
voice = ks.upload("reference.wav")
jobs = ks.submit_batch([
    {"type": "image", "model": "flux3-klein", "prompt": "a lighthouse", "idempotency_key": "shot-1"},
    {"type": "speech", "model": "fish-drama-3", "text": "At dusk, the lamp was lit.",
     "voice": voice, "voice_text": "The exact words in reference.wav.", "idempotency_key": "line-1"},
], idempotency_key="film-ready-stage-v1")
for job in jobs:
    print(job.id, job.waiting_for, job.eta_s)  # ETA can be None
for job in jobs:
    job.wait().save("outputs/")
```

1..100 ready independent jobs, within your tier's remaining open-job quota, are published atomically.
The response order matches input order. Keep file IDs and payload identical when reusing a batch key;
a changed payload gets 409. Automatic HTTP retries reuse the prepared payload. For retries across
separate calls/processes, upload once and retain the file IDs; re-uploading local inputs creates different
IDs. Most batch inputs also accept local paths or bytes, which the SDK uploads before publication.
For `voice_lora`, supply file IDs only.

Core owns family batching and mode switches. Content is default; during owner text sessions your media
waits and resumes automatically after the 30-minute text idle hold. `text` and `qwen3.8-flash` require the
same permission. The SDK read timeout defaults to 1,800 seconds; use text_job for durable owner text.

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
