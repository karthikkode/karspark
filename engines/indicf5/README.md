# IndicF5 worker

The [ComfyUI overlay](../ace-music-v1-flash/Dockerfile) includes an offline
`/opt/indicf5/venv` that shares the pinned CUDA Torch runtime. It has no service or port.
See the [pilot contract](../../recipes/indicf5/README.md) for inputs and model storage.

The builder verifies the installed revision marker, copies only the model card and
[four checked Python sources](source.sha256) from the pinned AI4Bharat download,
and removes import-time Chinese segmentation and the unused BigVGAN filter import.
Only the character tokenizer and Vocos path are used. The package initializers are empty.
The worker checks model, vocabulary and decoder configuration hashes before construction.
[Runtime artifacts](runtime.sha256) are fetched by exact name and digest. The image uses
the EnCodec package source for Vocos imports and does not execute the package installer.
No third-party model loader, automatic weight download or laptop inference is involved.

### Owner-only speech adapter extension

Core r52 and ComfyUI r33 add [Indic-Speak and Svara](../../recipes/speech-adapters/README.md) to `voice_lora`.
Use `indic-speak-lora` or `svara-tts-v1-lora` with a training manifest. The release checks
the SNAC token layout and both decoders offline. The combined memory gate remains pending.
