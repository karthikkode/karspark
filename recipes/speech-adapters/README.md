# Discrete speech LoRA trials

Use owner-only `voice_lora` through `comfyui:comfy`. The pilot shares the 50 GiB admission check,
one GPU reservation, six-hour active timeout and thermal pauses with IndicF5. Both models use
the [training manifest](../indicf5/README.md#inputs-and-outputs) with action `train`.
The reference index selects a recording for codec comparison. Use only authorized speaker data.

| API model | Checkpoint under ~/models/audio | Revision |
|---|---|---|
| indic-speak-lora | indic-speak | bodhan-ai/indic-speak@76e0814f189321efe550011850cd288dae366aad |
| svara-tts-v1-lora | svara-tts-v1 | kenpath/svara-tts-v1@db8a02fc1e4eab827ff6dda5bed3b56d4d2dd51e |
| Shared codec | snac-24khz | hubertsiuzdak/snac_24khz@d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec |

The [worker](../../engines/indicf5/discrete.py) encodes the supplied WAVs with SNAC 24 kHz.
It uses the installed Indic-Speak inference format with its converted Vocos decoder, or
[Kenpath's standard prompt](https://github.com/Kenpath/svara-tts-inference/blob/main/tts_engine/encoder.py)
with the SNAC decoder for Svara. Only the four attention projections per layer get rank-32 updates.
Train for four passes at up to 4,096 padded tokens per batch with prompt loss masked.
Per-job code caches live under the ordinary checkpoint directory. Adapters and Adam state stay
under `~/models/audio/speech-adapters/<job-id>/`. Pauses take effect at clip, update or
reading boundaries. Recovery uses a deterministic schedule and checks the manifest hash.

Collect report.json, codec comparisons, stock Telugu readings and epoch 1, 2 and 4 probes.
The base uses a built-in speaker and the adapters use the dedicated Pilot label. A missing probe
means no complete audio frame was generated. Check each output by ear. No quality threshold
or co-resident validation is implied. Do not commit recordings, labels or private weights.

## Indic-Speak sampler comparison

ComfyUI r34 accepts an owner-only Indic-Speak audition manifest using the original training
seed and an existing epoch 1–4. The mandatory single reference WAV is checked for integrity.
The speaker comes entirely from the adapter. The optional `profiles` list defaults to
`["original"]`. Each line uses the same seed across profiles. Each generated sequence is
decoded with Vocos and stock SNAC. See report.json for incomplete or dropped frames and
end markers. Listen for dropped words even on structurally valid outputs.

| Profile | Temperature | Top p | Repetition penalty | Constrain codebooks |
|---|---:|---:|---:|---|
| original | 0.60 | 0.90 | 1 | no |
| guarded | 0.60 | 0.90 | 1 | yes |
| precise | 0.43 | 0.82 | 1.04 | yes |
| fluid | 0.76 | 0.95 | 1.06 | yes |

At most 100 line and profile pairs. Each pair is a pause boundary. No weights are updated.

### Eight-pass speech experiments

ComfyUI r35 supports optional manifest field `experiment` for owner-only Indic-Speak and Svara
training and audition. Select `attention32` for attention at rank 32 and peak LR 0.0001, or
`expanded64` for rank 64 attention plus gate, up and down projections at peak LR 0.00005.
Both save eight epoch checkpoints and read probes at epochs 2, 4, 6 and 8. The default
four-pass training schedule is unchanged. Match the experiment and seed for audition.
Svara uses only the SNAC decoder. Combined memory validation remains pending.

In ComfyUI r36, owner-only Indic-Speak audition manifests accept optional numeric
`strength` from 0 to 1.25. The default 1 preserves the trained adapter. Zero bypasses
its contribution and values above 1 amplify it. The worker scales each projection's
LoRA residual once and records the setting in report.json. Stored weights stay unchanged.
