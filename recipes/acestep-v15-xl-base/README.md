# ACE-Step 1.5 XL Base

Submit an instrumental cue through karspark-core in content mode. The `music` job runs inside the `comfyui:comfy` recipe and shares its 50 GiB admission budget. The weights are mounted read-only and the music worker exits at the end of the job.

| Source | Revision | Spark weights |
| --- | --- | --- |
| [ACE-Music/acestep-v15-xl-base-diffusers](https://huggingface.co/ACE-Music/acestep-v15-xl-base-diffusers) | `8f40447d21ee59ad4dcee6c99ce248027410bfec` | `~/models/audio/acestep-v15-xl-base` |

The selected 23 runtime files total 11,521,597,756 bytes. The condition encoder already contains the silence latent needed by the model. [Pinned files](https://huggingface.co/ACE-Music/acestep-v15-xl-base-diffusers/tree/8f40447d21ee59ad4dcee6c99ce248027410bfec)

```bash
scripts/fetch-model.sh ACE-Music/acestep-v15-xl-base-diffusers \
  8f40447d21ee59ad4dcee6c99ce248027410bfec audio/acestep-v15-xl-base \
  model_index.json 'audio_token_detokenizer/*' 'audio_tokenizer/*' \
  'condition_encoder/*' 'scheduler/*' 'text_encoder/*' 'tokenizer/*' \
  'transformer/*' 'vae/*'
```

## Generate a cue

Submit to `POST /v1/jobs` or use the MCP tool `generate_music`. This pilot accepts a text description with optional tempo and key. The supported duration is 10–30 seconds. Describe the instruments and the space to leave for dialogue. Keep the narration and picture in the editor so placement stays sample-accurate.

```json
{
  "type": "music",
  "model": "acestep-v15-xl-base",
  "prompt": "Quiet electronic documentary underscore. Muted bass pulse, soft glass harmonics and space for a narrator.",
  "bpm": 80,
  "keyscale": "D minor",
  "duration": 25,
  "seed": 38156
}
```

Collect `music.wav` (48 kHz stereo PCM) and `receipt.json` from the job's output files. Save both when retaining a training example. The worker uses 50 steps, guidance 7.0 and shift 3.0. Tempo and key guide the generation. [Generation controls](https://huggingface.co/docs/diffusers/api/pipelines/ace_step)

## Narrated-scene trial on December 12, 2026

All 23 runtime files matched the pinned Hugging Face file hashes on the Spark. A 25 s instrumental cue for the ASML laser-and-mirrors scene used the text-to-music path with seed 38156, a requested tempo of 80 BPM and a requested key of D minor. The editor mixed the cue under the original narration. The music worker was introduced in core r47 and ComfyUI r28. This job ran on core r49 and ComfyUI r30 with the same worker code and Fish r21 resident.

| Measurement | Result |
| --- | --- |
| Worker elapsed time / core job run time | 76.97 s / 80.51 s |
| Output | 1,200,000 samples per channel at 48 kHz, PCM16 stereo |
| Peak CUDA allocation reported by PyTorch | 12.03 GiB |
| Highest whole-host usage / temperature sampled during the job | 72.7 GiB / 64.3 °C, eight distinct core telemetry samples |
| Raw music WAV SHA256 | `d9dd334a951ad1a543c32e733458e4743d6255a45bbd16f33788369a25e812c6` |

The first render supplied the music bed. The energy-onset check found no qualifying attack within 450 ms of the requested flash at 6.50 s. Frame-accurate emphasis requires placing a separately identified attack on the timeline.

For the synchronized version, a second `music` job requested a single low metallic percussion note with seed 1066 and a 10 s duration. It completed in 92.56 s of core job run time. The editor extracted samples [960, 32928) of that recording, placed its measured attack at scene sample 312000 (frame 156 at 24 fps) and applied a −16.889 dB gain. The detector used a 2 ms window. The accent's sample peak follows the target by 20 ms. The finished 25 s video measures −18.72 LUFS integrated and −1.38 dBTP, with narration 14.76 dB above the combined music over active speech. The original dry narration, both model requests and receipts, both raw WAVs, the two editable music tracks and the sample-level edit record were retained in the scene trial.

Indic-Transcribe returned the same spoken words on the dry and finished mixes apart from splitting the contraction “wouldn’t” into two tokens. The scene script contained 53 reference words. This is an automatic intelligibility check on this specific mix.
