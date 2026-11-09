# English and Telugu transcription: model selection and rollout

Status: implemented and sample-validated for user trial, 2026-11-09 (core r33 / ComfyUI r17).
The deployed two-mode service uses Indic-Transcribe Core for English and Telugu/mixed speech. The earlier Telugu recipes used Whisper Turbo and `vasista22/whisper-telugu-small`; English
ASR used Parakeet in the retired realtime voice recipe. None of those recipes is currently callable.

The owner prioritises transcription accuracy because downstream work depends on the transcript.
Model selection and a representative accuracy evaluation precede activation. This document records the design. The measured results and remaining errors are in
[transcription-validation.md](../transcription-validation.md).

## Output requirement confirmed by the owner

Recognition accuracy takes priority for Telugu–English mixed speech. English-only recordings must
produce English in Latin script. For the first Core evaluation, use explicit `language=en` for
English-only recordings and `language=te` for Telugu-dominant mixed recordings; Core's documented
Telugu output renders embedded English words in Telugu script. This script policy must not be
mistaken for evidence that both languages were recognized correctly. Evaluate code-switched words,
names and numbers explicitly, and preserve raw output without translation or speculative rewriting.
Mixed-script Latin output is not being selected at the expense of recognition accuracy.

## Candidate decision

| candidate | proposed role | evidence and limits |
|---|---|---|
| [Bodhan AI / AI4Bharat Indic-Transcribe Core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | first Telugu candidate; also evaluate Indian English | 1.2B, approximately 4.6 GB checkpoint; Canary architecture. Native-script output; code-mixed English words are rendered in the selected Indic script. Single-speaker input. |
| [Indic-Transcribe Flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex) | alternative when mixed-script or romanized output is required | More output modes, with lower reported recognition accuracy than Core. Select the output contract explicitly. |
| [AI4Bharat IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | established comparison candidate | Its maintainers now recommend Indic-Transcribe. This is not the first candidate for a new accuracy-focused installation. |
| [Adalat AI Koyal Telugu](https://huggingface.co/adalat-ai/koyal-te-120m-1.0) | optional independent Telugu comparison | Compact monolingual recognizer trained for punctuation and numeral rendering. Its evaluation does not establish superiority over Core on the owner's recordings. |
| [NVIDIA Parakeet Unified English](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | English comparison / possible English backend | English offline and streaming ASR; not a Telugu model. Retained Parakeet v2 is another available English baseline. |
| [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | later accuracy comparison if justified | NVIDIA lists Telugu as supported but potentially needing fine-tuning. A larger model and new runtime are not evidence of better Telugu recognition. |

The [AI4Bharat release](https://ai4bharat.iitm.ac.in/blog/bodhan-asr/) establishes the provenance of
Indic-Transcribe. Published benchmark scores from different datasets, normalizers and scoring methods
must not be combined into a single ranking. WER, orthographically informed WER and rich-orthography
error scores measure different things. The first choice remains a candidate until tested locally.

Core's reviewed model-card revision is `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537`;
Flex is `ecba9bac9013c0340fe814b336897ee51ed80be9`. Pin the selected checkpoint and its source
to a full revision, inspect its code, and retain the required licence notices in the built image.
Use the unquantized checkpoint first; evaluate any precision change separately.

## Access and download prerequisite

Access was initially blocked (HTTP 403); the owner enabled access and approved the checkpoint
on 2026-11-09. The pinned files were downloaded through `scripts/fetch-model.sh`, excluding duplicate
NeMo weights. Source was inspected before building; CPU checks confirmed exact resampling and silence
boundaries. No terms were accepted on the owner's behalf and no token was printed. Runtime source and
licence notices are copied into the image, while weights remain under `~/models/audio/indic-transcribe-core`.

## Integration contract

Keep **content** and **text** as the only modes. Voice/transcription tools belong to content.

1. Add a `transcription` job capability with a required uploaded `audio` input and explicit
   `language: en|te`. Expose it through `/v1/jobs`, atomic batches, MCP `transcribe_audio` and Python
   `Karspark.transcribe`. Use the same ownership, quota and idempotency rules as other media work.
2. Run an on-demand transcription worker inside the existing media adapter, like IndexTTS. Core
   owns its admission, family eviction and GPU reservation. It is not an extra public service or
   independently managed container. Audit the pinned model implementation and verify its dependency
   compatibility before building the image; never install packages on the host.
3. Transcription is a model family. Confirm prior cache/worker eviction before loading it; terminate
   and await its worker on `/v1/free`. An uncertain stop keeps the GPU reservation. Measure the
   combined resident and activation peaks before recording the changed profile as validated.
4. Follow the model's long-form procedure: resample once to 16 kHz mono, split at natural pauses,
   keep pieces within its trained duration, and save completed chunks durably. Check pause/cancel
   between chunks so mode changes and thermal holds preserve completed work. Never silently truncate
   a long input, collapse repetitions or discard failed chunks and publish a successful transcript.
5. Return UTF-8 `transcript.txt` and structured `transcript.json`, including language, exact model
   revision, source duration and chunk provenance. Retain the raw recognizer output separately from
   any optional punctuation, number normalization or script conversion.
6. Do not label chunk windows as word timestamps. Core's documented interface returns text; exact
   subtitle/cut boundaries require a separately validated acoustic alignment path. Unknown alignment
   or quality stays unknown rather than becoming a fabricated confidence score.

## Accuracy acceptance before downstream use

Use a fixed, human-corrected set of representative recordings, not just synthesized round-trip audio.
Include Telugu narration and conversational speech, accents/dialects, English code-switching, names,
places, amounts, dates, fast speech, background noise, silence and long recordings. Keep the reference
text and the scoring conventions under version control without committing private audio.

- Compare all candidates on exactly the same clips and references. Report substitutions, deletions,
  insertions, WER and CER per clip and category. Keep a raw score and a documented normalized score;
  do not erase errors in numbers, names, negations or repetitions merely to improve an aggregate.
- Review names, numbers, negation, repeated takes and missing phrases explicitly. The owner should
  approve tolerances against the downstream use; a low average error rate alone is insufficient.
- Exercise malformed/empty audio, speech-free spans, language mismatches, long-form chunk boundaries,
  pause/resume, cancellation, core restart and output ownership. Flag anomalies for review. A completed
  inference call does not establish transcript correctness, and agreement between two models does
  not prove correctness either.
- Validate English and Telugu independently. Prefer one checkpoint for both only if it meets both
  accuracy requirements; otherwise select the language-specific winners.
- Keep the rollout in validation until the accuracy review and whole-box memory/thermal measurements
  pass. Record versions, input sizes, results and remaining limitations, then update recipes, registry,
  agent instructions, MCP instructions, API/SDK documentation and the deployment validation record.

## Release outcome

The owner requested industry-standard samples because private reference recordings were unavailable,
and will provide feedback during normal use. The release uses fixed FLEURS and human-read CS-FLEURS
subsets, with raw results preserved and script/scoring limitations disclosed. The trial is not a claim
that every transcript or precise cut boundary is correct. See [the usage guide](../transcription.md)
and [validation evidence](../transcription-validation.md).
