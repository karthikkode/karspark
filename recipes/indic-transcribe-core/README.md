# Indic-Transcribe Core

| item | value |
|---|---|
| upstream | [Bodhan AI / AI4Bharat](https://huggingface.co/bodhan-ai/indic-transcribe-core) |
| revision | `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537` |
| weights | `~/models/audio/indic-transcribe-core`; FP32 safetensors on disk, upstream-default BF16 CUDA inference |
| public model / job | `indic-transcribe-core` / `transcription` |
| recipe / mode | `comfyui:comfy` / content; existing loopback port 10020 through core :8080 |
| runtime | ComfyUI r17's on-demand worker; shares the 50 GiB budget and global media reservation |
| licence | Indic Open Model License v1.0 and base-model terms; original notices copied into the image |
| state | deployed for user trial after public-sample and lifecycle validation; individual transcripts remain unreviewed |

Fetch only the selected runtime's files, not the duplicate `.nemo` weights:

```bash
scripts/fetch-model.sh bodhan-ai/indic-transcribe-core e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537 audio/indic-transcribe-core '*.json' '*.py' '*.safetensors' '*.model' '*.md' requirements.txt
```

The gated download requires approved access. `HF_REVISION` records the pinned source; the image builder
verifies it before copying audited source/licence files. Weights remain read-only under `~/models`;
runtime Hub downloads are disabled. A dedicated venv pins soundfile 0.14.0 and reuses the image's torch
2.13/cu130, torchaudio 2.11, Transformers 5.20.2 and sentencepiece 0.2.2.

Use explicit `language=en` for English-only, `language=te` for Telugu/mixed English or `language=hi` for
Hindi/mixed English (Devanagari output; English words come back in Devanagari). Raw repetitions
are preserved, source preprocessing is retained, EOS is checked before completion, and <=30-second
chunks are saved durably. See [transcription.md](../../docs/transcription.md) for the API and limits.
Recorded [validation](../../docs/transcription-validation.md) covers 70 public human-read clips,
275.64 s pause/resume, cancellation, malformed audio and shared-family handoffs. It does not certify
unseen accents, noise, speaker overlap or exact word boundaries.
