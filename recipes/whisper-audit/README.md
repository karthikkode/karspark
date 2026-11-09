# Whisper source-content audit

**Inactive in the two-mode service:** retained recipe and weights for history, in no active mode and not
callable through core. Dedicated legacy modes are retired. Measurements and descriptions below are
historical; restoring this recipe needs a separate routing/memory review. See [registry](../../docs/registry.md).

Model openai/whisper-large-v3-turbo at 41f01f3fe87f28c78e2fbf8b568835947dd65ed9,
~/models/audio/whisper-large-v3-turbo, MIT upstream license.
Recipe whisper-audit:audit, model whisper-telugu-audit, port 10051, 8 GiB budget.
Image karspark/whisper-audit:1.0.0-r4. Native audio input with deterministic Telugu
transcription for caption/story-label checking. Primary cut decisions remain native
listening against fixed source span IDs. Planned until the benchmark runs.

2026-11-03: r2 derives missing legacy language/task token metadata from the model tokenizer. Telugu transcription may now feed project-approved transcript-based retake editing; timestamps remain source speech boundaries, not word alignment.

r3 supports optional audio_word_timestamps (Whisper attention/DTW alignment). Small fine-tune uses upstream base-small alignment heads; validate against acoustic boundaries before destructive edits.
