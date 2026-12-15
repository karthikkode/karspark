# English and Telugu transcription

Recorded-audio transcription runs in **content mode**, sharing the media queue, GPU reservation,
family eviction and thermal guard. The modes remain content and text. The public model is
`indic-transcribe-core`, Bodhan AI / AI4Bharat's Canary-based recognizer, pinned to
`e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`. It loads on demand inside the existing media container.
The old Whisper audit and realtime voice routes remain inactive.

## Language and input

| required language | audio | output |
|---|---|---|
| `en` | English-only | English in Latin script, potentially uppercase |
| `te` | Telugu, including mixed English | Native Telugu script; English words may be rendered phonetically in Telugu |
| `hi` | Hindi, including mixed English | Devanagari; English words come back in Devanagari ("GDP" → "जीडीपी") |

This is transcription, not translation. Raw words are not rewritten by another language model.
Spoken numbers may remain words. Missing/other language codes are rejected rather than guessed.

Inputs: uploaded WAV, FLAC, MP3 or Ogg that libsndfile can decode; mono/stereo, 8–192 kHz, up to one
hour, subject to the key tier's upload limit. Float32 audio is downmixed and resampled once using the
audited upstream torchaudio sinc-interpolation/rounding implementation. No PCM16 requantization is
introduced before recognition. The one-hour cap is an admission limit, not a sustained-load benchmark.

## Submit

Upload through `POST /v1/files`, then send this to `POST /v1/jobs` (or include it in an atomic batch):

```json
{"type":"transcription","audio":"file_...","language":"te","idempotency_key":"meeting-01-te"}
```

MCP: `transcribe_audio(audio=<file_id>, language="en"|"te", wait_s=50, priority?, idempotency_key?)`.
Successful replies include text and quality metadata when they fit the reply budget; complete files
remain available through their URLs. Use job waits/events and idempotency rather than duplicate submits.

Python SDK:

```python
job = ks.transcribe("recording.wav", language="te", idempotency_key="meeting-01-te").wait()
text = job.text
details = job.transcript
flags = details["quality"]["flags"]
job.save("transcript-output")
```

Paths/bytes upload automatically, including transcription items in mixed batches. Video's existing
`audio="none"|"sfx"` parameter retains its meaning. Transcription queues during text mode and its hold.

## Outputs, checkpoints and quality

Jobs publish UTF-8 `transcript.txt` and `transcript.json`. JSON records model revision, language/script,
source duration, raw per-chunk text, preprocessing, quality flags and contiguous source sample windows.
Windows cover every decoded sample; they are **not word alignment, subtitle timing or edit boundaries**.

Long audio follows upstream silence cuts near 25 seconds with a 30-second maximum. Completed chunks
are fsynced and matched to audio/language/revision before reuse. User pause/cancel, thermal holds and
text transitions yield between chunks. `/v1/free` waits for child exit and refuses active jobs; an
unconfirmed stop keeps core's GPU reservation. Fresh ASR activation checks for 16 GiB whole-box
available memory, waiting up to 60 seconds with pause/cancel withdrawal.

Every output has `quality.status="unreviewed"`. Flags can include `empty_transcript`, `silent_audio`,
`low_audio_level`, `repeated_phrase`, `hard_chunk_boundary` and `unexpected_telugu_script` on an English
request. Flags do not rewrite the words; no flags is not a correctness guarantee. Generation without
EOS fails instead of publishing a length-limited partial transcript. Malformed, non-finite, overlong
or unsupported input fails with an explanation. Repetitions are retained because they may be real retakes.

Review names, quantities, dates, negations and omissions before downstream edits. Exact cuts need a
separately validated acoustic aligner. Retention/ownership are the same as other jobs and files.

## Validation

Core r33 / ComfyUI r17 are the runtime. The trial release sets `transcription_validated: true`.
For an unvalidated replacement, `transcription_validated: false` restricts admission
to the owner (project keys get 503), and models report `validation_only: true`. Normal project admission
requires the flag to be true after recorded validation. `content_memory_validated` separately records
co-residency measurements. Neither gate claims every future transcript is correct.

The live sample uses 25 English and 25 Telugu [FLEURS](https://huggingface.co/datasets/mteb/fleurs)
test clips, plus 20 human-read Telugu–English [CS-FLEURS](https://huggingface.co/datasets/byan/cs-fleurs)
clips, 782 seconds total. These are fixed subsets, not complete benchmark runs. CS-FLEURS English
references use Latin script, so string WER includes Core's native-script rendering mismatch.

`scripts/score-transcriptions.py` records raw/normalized WER and CER with substitutions, deletions and
insertions. Normalization removes case/punctuation differences only; numbers, words and scripts are
retained. Results must identify the sample/revision and limitations, not claim universal accuracy.
See [transcription-validation.md](transcription-validation.md) for the exact results and remaining errors.
