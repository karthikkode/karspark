# voice (cold calls)

**Inactive in the two-mode service:** retained recipe and weights for history, in no active mode and not
callable through core. Dedicated legacy modes are retired. Measurements and descriptions below are
historical; restoring this recipe needs a separate routing/memory review. See [registry](../../docs/registry.md).

| | |
|---|---|
| Purpose | realtime speech for practice cold calls: streaming ASR + TTS |
| ASR weights | `nvidia/parakeet-tdt-0.6b-v2` @ `ae9ad07059c7c739ffaf932226a8fe64ae2620b0` → `~/models/audio/parakeet-tdt-0.6b-v2` |
| TTS weights | `hexgrad/Kokoro-82M` @ `f3ff3571791e39611d31c381e3a41a3af07b4987` → `~/models/audio/kokoro` |
| Fetch | `scripts/fetch-model.sh nvidia/parakeet-tdt-0.6b-v2 ae9ad07059c7c739ffaf932226a8fe64ae2620b0 audio/parakeet-tdt-0.6b-v2` and the same form for Kokoro |

## Recipes

| id | engine | memory | notes |
|---|---|---|---|
| `voice:voice` (models `parakeet-tdt-0.6b-v2`, `kokoro`, mode `coldcall`, port 10040) | `karspark/voice:1.0.0-r4` (NeMo ASR 3.0.0 + Kokoro 0.9.4) | 12 GiB budget, measured on deploy | partials re-decode the growing buffer in a threadpool, one decode at a time across sessions, at most every ~0.3 s of new audio (r4); TTS streams one complete WAV per sentence |

## Measured (2026-10-28, on the box)

- Mode switch coding → coldcall: 29.7 s (includes engine start + model load).
- Container memory: 2.9 GiB of the 16 GiB cap (12 GiB mode budget).
- TTS (US female, core → engine): first byte 0.11–0.15 s; 3 s of audio in 0.17 s.
- ASR: TTS clip round-trip 0.38 s, exact transcript, 6 partials streamed.
- Caller stack (laptop → Spark): Kokoro first-audio 86–1239 ms (first call warm-up).
