# Telugu-specific caption audit

**Inactive in the two-mode service:** retained recipe and weights for history, in no active mode and not
callable through core. Dedicated legacy modes are retired. Measurements and descriptions below are
historical; restoring this recipe needs a separate routing/memory review. See [registry](../../docs/registry.md).

Model vasista22/whisper-telugu-small at 717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc.
Weights: ~/models/audio/whisper-telugu-small. Convert pytorch_model.bin to
model.safetensors using scripts/convert-weights.sh with weights_only loading.
Recipe whisper-te-small:audit, public whisper-te-small-audit, port 10053, 4 GiB.
Reuses karspark/whisper-audit:1.0.0-r4 with the same deterministic caption-only API.
This model is a content audit, not the primary audio-edit decision source.

2026-11-03: r2 derives missing legacy language/task token metadata from the model tokenizer. Telugu transcription may now feed project-approved transcript-based retake editing; timestamps remain source speech boundaries, not word alignment.

r3 supports optional audio_word_timestamps (Whisper attention/DTW alignment). Small fine-tune uses upstream base-small alignment heads; validate against acoustic boundaries before destructive edits.
