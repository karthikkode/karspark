# Maya 2 Native

Reference-conditioned narration in Hindi and the other languages supported by Maya's local checkpoint.
The model runs as a per-job worker in [`comfyui:comfy`](../comfyui/README.md) in content mode.

| Component | Revision | Spark path | License |
| --- | --- | --- | --- |
| [Maya 2 Native](https://huggingface.co/maya-research/maya2-native/tree/76aedafc325fb72413569a0e15121d58ea2ac312) | `76aedafc325fb72413569a0e15121d58ea2ac312` | `~/models/audio/maya2-native` | Apache-2.0 |
| [Kyutai Mimi](https://huggingface.co/kyutai/mimi/tree/89091b3e466eb6a9d11e537bf26b144f194978f7) | `89091b3e466eb6a9d11e537bf26b144f194978f7` | `~/models/audio/mimi` | CC BY 4.0 |
| [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286) | `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` | `~/models/audio/ecapa-voxceleb` (existing safetensors) | Apache-2.0 |
| [Inference source](https://github.com/MayaResearch/maya2-native/tree/c6b376868e268551d065c4206193e96257bef4a1) | `c6b376868e268551d065c4206193e96257bef4a1` | shipped in `karspark/comfyui:0.42.4-r22` | Apache-2.0 |

## Usage

After deployment, upload a clean single-speaker recording to core. Aim for 3–10 seconds in the
narrator's natural Hindi delivery, with a verbatim transcript. Reference recordings up to 30 seconds
are accepted. The worker uses the waveform and ECAPA speaker embedding together. The transcript guides
the clone alongside the waveform. Use a voice the speaker has authorised you to clone.

```json
{
  "type": "speech",
  "model": "maya2-native",
  "text": "अब हम देखते हैं कि राजकोषीय घाटे की गणना कैसे की जाती है।",
  "voice": "file_…",
  "voice_text": "आज हम बजट की तीन मुख्य बातों को समझेंगे।"
}
```

`lang` (output) and `voice_lang` (reference) each default to `hi`. Set them independently for
cross-language cloning. They accept `as`, `bn`, `en`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`
and `te`. Submit one chunk of 1–700 text characters and a 1–4,000 character reference transcript.
Optional `seed`, `temperature`, `top_p` and `top_k` control sampling. The result is a 24 kHz mono PCM WAV.
Pausing or cancelling waits for the current chunk boundary. Resume can reuse a completed chunk.

## Validation

Maya uses a dedicated family in the shared media queue. The worker requires 16 GiB of available
Spark memory before loading and exits at job completion. The publisher measured a 9.2 GB single-slot
GPU allocator loading peak plus CUDA context on its test hardware. The first Spark clone took
37.14 active seconds and peaked at 71.24 GiB whole-box use with Fish resident. See the
[release evidence](../../docs/content-validation.md#maya-2-native-candidate-2026-12-06) for pending
handoff checks and the [registry](../../docs/registry.md#maya-2-native-live-validation) for model pins.
