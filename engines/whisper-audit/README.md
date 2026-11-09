# Local Telugu caption auditor

Image karspark/whisper-audit:1.0.0-r4, inheriting audio-listener r2.
Whisper large-v3-turbo, Telugu forced, deterministic decoding. All audio remains local.
For source-content/caption checking only; not a transcript-first cleanup implementation.
Access through core's chat proxy with one 16kHz input_audio up to 30 seconds.

2026-11-03: r2 derives missing legacy language/task token metadata from the model tokenizer. Telugu transcription may now feed project-approved transcript-based retake editing; timestamps remain source speech boundaries, not word alignment.

r3 supports optional audio_word_timestamps (Whisper attention/DTW alignment). Small fine-tune uses upstream base-small alignment heads; validate against acoustic boundaries before destructive edits.
