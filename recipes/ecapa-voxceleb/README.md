# ECAPA-TDNN speaker similarity

| item | value |
|---|---|
| upstream | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache-2.0; VoxCeleb 1+2, EER 0.80% on VoxCeleb1-O) |
| revision | `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` |
| weights | `~/models/audio/ecapa-voxceleb/embedding_model.safetensors` (83.2 MB, 231 tensors), converted from `embedding_model.ckpt` by `scripts/convert-weights.sh … tensors`; `hyperparams.yaml` and `README.md` kept for provenance; classifier and label encoder not fetched |
| public model / job | `ecapa-voxceleb` / `speaker_similarity` (MCP `check_speaker_similarity`, SDK `speaker_similarity`) |
| recipe / mode | `comfyui:comfy` / content; existing loopback port 10020 through core :8080. No new recipe, port or mode |
| runtime | per-job worker `engines/comfyui/speaker/worker.py` in `/opt/spk/venv` (speechbrain 1.1.2 on the image's torch 2.13/cu130, torchaudio 2.11) |
| family | none (a small utility like BiRefNet/LaMa): it never evicts a cached ComfyUI family, and its process exits before the job is final, so nothing stays resident next to Fish |

Fetch and convert (done 2026-11-27):

```bash
scripts/fetch-model.sh speechbrain/spkrec-ecapa-voxceleb 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 audio/ecapa-voxceleb embedding_model.ckpt hyperparams.yaml README.md
scripts/convert-weights.sh audio/ecapa-voxceleb/embedding_model.ckpt embedding_model.safetensors tensors
```

The worker reproduces SpeechBrain's `EncoderClassifier.encode_batch` (Fbank 80 → sentence mean
normalisation → ECAPA_TDNN, 192-d embedding) with a strict `load_state_dict`; no `hyperparams.yaml`,
Pretrainer or Hub code runs. `scripts/validate-speaker.sh` checks that parity in the built image on CPU
(random weights, tolerance 1e-5), the decode guards and the per-job worker lifecycle.

Audio: WAV/FLAC/MP3/Ogg that libsndfile decodes, mono/stereo, 8–192 kHz; channel mean and torchaudio
`sinc_interp_hann` resampling to 16 kHz. Reference 3–300 s, takes up to 600 s each, 1–500 takes per job.
Before CUDA activation the worker waits (≤ 60 s, pause-aware) for 4 GiB whole-box available memory.

Usage, output schema, validation results and thresholds: [docs/speaker-similarity.md](../../docs/speaker-similarity.md).
Measured live (2026-11-27, core r38 / ComfyUI r21, idle box): 3 takes 2.4 s including worker start;
435 takes (7,949 s of audio) 40.3 s; whole-box available memory at most 2.8 GiB lower during the job,
restored after it; no worker left running. GPU scores equal the CPU run within 0.0013. Details:
that doc and [registry](../../docs/registry.md).
