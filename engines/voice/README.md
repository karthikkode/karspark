# voice engine

Custom image `karspark/voice:1.0.0-r3`, built from this folder's Dockerfile
(Python 3.12 slim by digest, NeMo toolkit ASR, Kokoro, espeak-ng). It serves
Parakeet transcription with streaming partials and Kokoro speech streamed
per sentence. Weights are mounted from `~/models/audio`, never downloaded
(`HF_HUB_OFFLINE=1`). Internal API: see `server.py`. Bump `-rN` on any change.
