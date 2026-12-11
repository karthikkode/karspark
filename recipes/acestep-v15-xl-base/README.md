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
