#!/usr/bin/env bash
# CPU-only speaker-similarity checks in the built ComfyUI image: SpeechBrain parity on random weights, audio
# decoding guards and the per-job worker lifecycle. Loads no weights; no network, GPU or Docker socket.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${1:-spark}"
IMAGE="${KARSPARK_COMFY_CHECK_IMAGE:-$(sed -n 's/^.*\(karspark\/comfyui:[^ ]*\).*$/\1/p' "$ROOT/recipes/comfyui/comfy.yaml" | head -1)}"
# Release checks use the immutable image ID and its own code, with only the test harness supplied.
if [[ -n ${2:-} ]]; then
  [[ $2 =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
  exec ssh "$HOST" "docker run --rm -i --pull never --network none --runtime runc --cpus 2 --memory 4g --memory-swap 4g \
    --entrypoint /opt/spk/venv/bin/python $2 -" < "$ROOT/engines/comfyui/tools/check_speaker.py"
fi
ssh "$HOST" 'mkdir -p ~/scratch/.spk-check'
tar -C "$ROOT/engines/comfyui" -cf - adapter speaker tools/check_speaker.py | ssh "$HOST" 'tar -C ~/scratch/.spk-check -xf -'
ssh "$HOST" "d=~/scratch/.spk-check; docker run --rm --network none --memory 4g --memory-swap 4g \
  -v \$d/adapter:/opt/adapter:ro -v \$d/speaker/worker.py:/opt/spk/worker.py:ro -v \$d/tools:/opt/tools:ro \
  --entrypoint /opt/spk/venv/bin/python $IMAGE /opt/tools/check_speaker.py; result=\$?; rm -rf \$d; exit \$result"
