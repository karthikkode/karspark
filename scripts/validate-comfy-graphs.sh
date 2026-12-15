#!/usr/bin/env bash
# Check the ComfyUI adapter's graphs (working tree) with ComfyUI's own validator, on the Spark, CPU only.
# Loads no weights, so it is safe while another model owns the GPU.
#   scripts/validate-comfy-graphs.sh [ssh-host]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${1:-spark}"
IMAGE="${KARSPARK_COMFY_CHECK_IMAGE:-$(sed -n 's/^.*\(karspark\/comfyui:[^ ]*\).*$/\1/p' "$ROOT/recipes/comfyui/comfy.yaml" | head -1)}"
E="$ROOT/engines/comfyui"
# Release checks use the immutable image ID and its own code, with only the test harness supplied.
if [[ -n ${2:-} ]]; then
  [[ $2 =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
  tar -C "$E/tools" -cf - validate_graphs.py check_sampler.py |
    ssh "$HOST" "docker run --rm -i --pull never --network none --runtime runc --cpus 2 --memory 4g --memory-swap 4g \
      -v ~/models:/models:ro -e NODES_PARENT=/opt/comfyui/custom_nodes --entrypoint sh $2 \
      -c 'tar -xf - -C /tmp && python3 /tmp/validate_graphs.py'" 2>&1 |
    grep -E '^(OK|FAIL| |Traceback|.*Error:)'
  exit 0
fi
ssh "$HOST" 'rm -rf ~/scratch/.comfy-check && mkdir -p ~/scratch/.comfy-check'
tar -C "$E" -cf - adapter tools karspark_nodes extra_model_paths.yaml | ssh "$HOST" 'tar -C ~/scratch/.comfy-check -xf -'
ssh "$HOST" "d=~/scratch/.comfy-check; docker run --rm --memory 4g -v ~/models:/models:ro \
  -v \$d/adapter:/opt/adapter:ro -v \$d/tools:/opt/tools:ro -v \$d/karspark_nodes:/opt/karspark_nodes:ro -v \$d/extra_model_paths.yaml:/opt/comfyui/extra_model_paths.yaml:ro \
  --entrypoint python3 $IMAGE /opt/tools/validate_graphs.py 2>&1 | grep -E '^(OK|FAIL| )' ; rc=\${PIPESTATUS[0]}; rm -rf \$d; exit \$rc"
