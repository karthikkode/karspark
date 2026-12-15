#!/usr/bin/env bash
# Exercise the phone decode, composite, checkpoint and mux paths in the built image on CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${1:-spark}"
IMAGE="$(sed -n 's/^.*\(karspark\/comfyui:[^ ]*\).*$/\1/p' "$ROOT/recipes/comfyui/comfy.yaml" | head -1)"
if [[ -n ${2:-} ]]; then
  [[ $2 =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
  IMAGE=$2
fi
ssh "$HOST" "docker run --rm --pull never --network none --runtime runc --cpus 2 --memory 2g \
  -e CUDA_VISIBLE_DEVICES= -w /opt/studio --entrypoint python3 $IMAGE -m unittest -v test_worker test_matching"
