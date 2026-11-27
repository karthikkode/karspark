# Speaker similarity (voice-clone QA)

`speaker_similarity` checks that voice-clone takes still sound like the reference speaker. Whisper-style
word checks cannot catch a take whose words are right but whose voice or accent has changed; a speaker
embedding can. It runs in **content mode** on the existing ComfyUI recipe as a per-job worker, sharing
the media queue, GPU reservation and thermal guard. No mode, recipe, port or memory budget was added.

Model: SpeechBrain **ECAPA-TDNN** trained on VoxCeleb 1+2 (`speechbrain/spkrec-ecapa-voxceleb` at
`0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`, Apache-2.0), public name `ecapa-voxceleb`. See
[its recipe README](../recipes/ecapa-voxceleb/README.md) for weights and runtime.

## Submit

Upload the reference once and every take, then:

```json
{"type": "speaker_similarity", "reference": "file_ref...", "takes": ["file_a...", "file_b...", "file_c..."],
 "labels": ["c1-08-s11", "c1-08-s23", "c1-08-s37"], "idempotency_key": "ch1-speaker-v1"}
```

| field | meaning |
|---|---|
| `reference` | one audio file of the target speaker, 3–300 s (use the same clip the clone was made from) |
| `takes` | 1–500 audio files, each up to 600 s |
| `labels` | optional, one 1–200-character name per take, echoed in the output |
| `window_s`, `hop_s` | sliding windows inside each take; defaults 3 s and 1.5 s (`window_s` 1–10, `hop_s` 0.25–`window_s`) |

Audio: anything libsndfile decodes (WAV, FLAC, MP3, Ogg), mono or stereo, 8–192 kHz. It is downmixed and
resampled to 16 kHz as SpeechBrain does. One job per chapter or per batch of chunks is efficient: the
worker starts once per job (a few seconds) and exits when the job ends. The job also goes in atomic
batches. MCP: `check_speaker_similarity(reference, takes, labels?, ...)`. SDK:
`ks.speaker_similarity(ref, takes, labels=...)` then `job.speaker_scores`.

## Output: `speaker_similarity.json`

```jsonc
{"model": "ecapa-voxceleb", "model_revision": "0f99f2d0…", "window_s": 3.0, "hop_s": 1.5,
 "reference": {"duration_s": 84.32},
 "summary": {"takes": 3, "score_min": 0.5273, "score_median": 0.5424, "score_max": 0.873, ...},
 "takes": [{"index": 2, "label": "c1-08-s37", "duration_s": 20.341, "score": 0.5273,
            "min_segment_score": 0.3763, "min_segment_start_s": 0.0,
            "segments": [{"start_s": 0.0, "end_s": 3.0, "score": 0.3763, "speech_fraction": 0.95, "quiet": false}, ...]}],
 "scoring": "Cosine similarity ... Not calibrated ..."}
```

- `score`: cosine similarity (−1..1) between the embedding of the whole take and of the whole reference.
- `segments`: the same score for each window. The windows cover the whole take; the last one ends at the
  take's end. A window with under 30% speech (30 ms frames within 30 dB of the take's loudest) is
  `quiet` and left out of `min_segment_score`. A take shorter than one window is one window.
- Scores are **not calibrated probabilities**. They depend on the reference, the take's length and the
  text. Compare a take with its sibling seeds and set thresholds from known-good takes (below).

Pause/cancel stop at the next window batch; each finished take is fsynced and reused on resume. The
checkpoint is tied to the reference/take bytes, the windows and the model revision.

## Validation: PrepNavi Economy chapter 1 (2026-11-27)

435 Fish Drama 3 takes (145 chunks × seeds 11/23/37, 7,949 s of audio, 3.4–28 s each) against the
84.3-second reference they were cloned from. Karthik heard the voice and accent change in
`c1-08-s37`; its words were right (WER 0), so Whisper scoring passed it.

| take | score | min window | note |
|---|---|---|---|
| `c1-08-s37` | **0.527** | 0.376 | the take Karthik rejected: lowest of all 435, low in every window |
| `c1-08-s11` | **0.542** | 0.420 | its sibling scores just as low in every window. Not yet heard: listen before reusing it |
| `c1-08-s23` | 0.873 | 0.633 | normal; the take now in the chapter 1 narration |

Chapter distribution of `score`: min 0.527, 1st percentile 0.734, 5th 0.806, 10th 0.844, median 0.886,
max 0.928. After the two `c1-08` takes the next lowest is 0.689, so the outliers stand far apart.
Short takes score lower (under 8 s: 27 takes, median 0.820; 8 s and over: median 0.888). `min_segment_score`
median is 0.675; windows are noisier than whole takes.

Below 0.75 (review band): `c1-138-s37` 0.689 (the shortest chunk, 3.4 s; siblings 0.79/0.76; it is in the
narration at 44:23), `c1-58-s23` 0.732 (WER 0.4, not selected), `c1-97-s23` 0.734 and `c1-97-s37` 0.738
(all three `c1-97` seeds are 0.73–0.75, so it is the text, not one take), `c1-82-s23` 0.745.
Low windows that all three seeds share at the same time (`c1-78` ~30 s, `c1-82` 7.5 s) come from the
script, not from a drifting take.

**Suggested rule for this reference** (re-derive for another reference or model):

| rule | action |
|---|---|
| `score < 0.65`, or more than 0.20 below the best sibling seed | reject the take (caught both `c1-08` takes and nothing else) |
| `score < 0.75`, or more than 0.10 below the best sibling | listen before using; expect lower scores for takes under ~8 s |
| windows | use `min_segment_score`/`segments` to find *where* a take drifts. Don't reject on one low window when the siblings dip at the same place |

Scores were first computed with the job's own worker code on the Spark CPU (8 cores, no GPU): 390 s,
peak RSS 2.2 GiB. The deployed GPU job gave the same scores (within 0.0001 whole take, 0.0013 per
window): **40.3 s for all 435 takes** in one job, 2.4 s for three, and at most 2.8 GiB less whole-box
available memory while it ran. See the [registry](registry.md). This validates one speaker, one reference and one TTS engine;
it is not an accent classifier and does not certify unheard takes.
