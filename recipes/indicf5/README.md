# IndicF5 rank-32 voice pilot

Owner-only validation through `POST /v1/jobs` in content mode. The [ComfyUI recipe](../comfyui/comfy.yaml)
runs one [offline worker](../../engines/indicf5/worker.py) inside its 50 GiB budget. Core checks
50 GiB of available host memory before admission. Keep the shared thermal guard enabled.
The content memory profile remains pending. This is a private training and audition facility.
There is no general speech endpoint for a trained voice.

| Model | Capability | Engine | Base |
|---|---|---|---|
| `indicf5-lora` | `voice_lora` | `comfyui:comfy` | [AI4Bharat IndicF5](https://huggingface.co/ai4bharat/IndicF5/tree/fb652a96e508091045890dae5bb99fe511facbcf) |

## Inputs and outputs

Only use recordings with speaker permission. Keep recordings, manifests, private file IDs,
adapters and generated readings outside Git. Use one authorized owner key throughout.
Upload each WAV and one UTF-8 JSON manifest via core. Send their file IDs in this order.

```json
{"type":"voice_lora","model":"indicf5-lora","seed":42,"manifest":"file_0123456789abcdef","clips":["file_fedcba9876543210"]}
```

- For training the manifest has exactly `action` set to `train`, `clips`, `reference` and `probes`.
  Each clip has `id`, corrected `text`, PCM sample count `frames` and `sha256` of the entire WAV.
  Its index must match the corresponding file ID. Supply 1–5,000 unique mono PCM16 WAVs at
  24 kHz, each 1–15 seconds, up to 1 MiB each and eight hours total. The manifest limit is 4 MiB.
  Use a zero-based reference index and 1–8 fresh probes with only `id` and `text`.
- Use unique IDs of 1–64 ASCII alphanumerics, underscores or hyphens. Use printable text in the
  pinned vocabulary, at most 400 characters, without surrounding whitespace. Choose a clean,
  accurately labeled reference long enough for its text plus each target to fit its mel context.
  Generation uses the reference duration and relative UTF-8 lengths, with 4,096 frames maximum
  including the reference. Keep evaluation clips and evaluation scripts out of this request.
- For the final audition send only the reference WAV. The manifest has `action` set to `audition`,
  one entry in `clips`, `reference` set to 0, `adapter_job` set to the completed training job ID,
  `epoch` from 1 to 10 and 1–200 text-only `targets` in the probe format. Use the training seed.
- Both actions return `report.json` and 24 kHz mono PCM16 readings. The frozen base uses
  `base-<id>.wav` and the loaded adapter uses `eNN-<id>.wav`. Choose a checkpoint with the
  development probes before comparing any held-out recordings. Collect outputs within 48 hours.

## Training and recovery

The [backend](../../engines/indicf5/backend.py) strictly loads the EMA transformer and Vocos
from `~/models/audio/indicf5/model.safetensors` and checks the local vocabulary and
`~/models/audio/vocos-mel-24khz/config.yaml`. Only the rank-32 adapters are trainable.
The 132 projections cover queries, keys, values, attention outputs and both feed-forward
linears across 22 layers. Alpha is 32. The base and vocoder remain frozen.
A warmed seeded reading must agree with the zero adapter before and after a save and reload.

Run ten passes of conditional flow matching with BF16 autocast and FP32 AdamW parameters.
Use at most 24 examples and 9,600 padded frames per update. Shuffle the length-sorted batches
each pass. Peak learning rate is 0.0001 with 10% linear warmup and linear decay.
Clip the gradient norm to 1. Each update has independent deterministic seeds for noise and masks.
The report records compute time separately from synthesis and pauses. Progress shows elapsed
seconds per update after warmup and the mean from updates 11–50 on sufficiently long runs.

The only writable model area is `~/models/audio/indicf5-adapters/<training-job-id>/`.
The worker writes one safetensors adapter per epoch and an atomic recovery file including Adam
moments every 50 updates, at epoch ends and on pause. The recovery identity binds the model,
manifest, job and seed. No pickle loader is used. A completed training marker is required for
audition. These private model files outlive core's job artifacts, including after cancellation.
Core's normal thermal and mode pauses take effect at update or reading boundaries. A resumed job
reuses finished readings and rebuilds CPU features as needed. The worker exits before releasing
the slot. Evaluate base and adapters with the same reference, seeds and 32-step Euler settings
with classifier-free guidance 2 and sway −1. Training probes run after passes 1, 3, 5 and 10.

## Release check

Use the [standard release procedure](../../docs/standard.md#release-procedure).
The [CPU check](../../scripts/validate-indicf5.sh) uses the exact candidate image ID,
a read-only checkpoint and synthetic audio. It checks the loader, gradients, decoder,
zero initialization, bounded batching, interrupted training and paired output recovery.
On 16 December 2026 a 1,660-update run completed all ten passes in one attempt.
Updates took 21 min 47 s in total. With preflight, saves and 20 readings the job took
23 min 18 s. PyTorch allocated up to 9.151 GiB. [Telemetry and limits](../../docs/content-validation.md#indicf5-training-on-2026-12-16).
The mixed-workload memory gate remains open.
