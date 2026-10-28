# voice (cold calls)

| | |
|---|---|
| Purpose | realtime speech for practice cold calls: streaming ASR + TTS |
| ASR weights | `nvidia/parakeet-tdt-0.6b-v2` @ `ae9ad07059c7c739ffaf932226a8fe64ae2620b0` → `~/models/audio/parakeet-tdt-0.6b-v2` |
| TTS weights | `hexgrad/Kokoro-82M` @ `f3ff3571791e39611d31c381e3a41a3af07b4987` → `~/models/audio/kokoro` |
| Fetch | `scripts/fetch-model.sh nvidia/parakeet-tdt-0.6b-v2 ae9ad07059c7c739ffaf932226a8fe64ae2620b0 audio/parakeet-tdt-0.6b-v2` and the same form for Kokoro |

## Recipes

| id | engine | memory | notes |
|---|---|---|---|
| `voice:voice` (models `parakeet-tdt-0.6b-v2`, `kokoro`, mode `coldcall`, port 10040) | `karspark/voice:1.0.0-r3` (NeMo ASR 3.0.0 + Kokoro 0.9.4) | 12 GiB budget, measured on deploy | partials re-decode the growing buffer; TTS streams per sentence |

## Measured

Filled in on first deploy (load time, memory, partial/first-audio latency).
