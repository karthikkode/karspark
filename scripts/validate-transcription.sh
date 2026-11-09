#!/usr/bin/env bash
# CPU-only checks: loads no models/weights, network, GPU or Docker socket in the test container.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${1:-spark}"
IMAGE="${KARSPARK_COMFY_CHECK_IMAGE:-$(sed -n 's/^.*\(karspark\/comfyui:[^ ]*\).*$/\1/p' "$ROOT/recipes/comfyui/comfy.yaml" | head -1)}"
ssh "$HOST" 'mkdir -p ~/scratch/.asr-check'
tar -C "$ROOT/engines/comfyui" -cf - adapter asr tools/check_asr.py | ssh "$HOST" 'tar -C ~/scratch/.asr-check -xf -'
ssh "$HOST" "d=~/scratch/.asr-check; docker run --rm --network none --memory 4g --memory-swap 4g \
  -v \$d/adapter:/opt/adapter:ro -v \$d/asr/worker.py:/opt/asr/worker.py:ro -v \$d/tools:/opt/tools:ro \
  --entrypoint /opt/asr/venv/bin/python $IMAGE /opt/tools/check_asr.py; result=\$?; rm -rf \$d; exit \$result"
