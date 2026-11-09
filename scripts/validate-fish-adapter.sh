#!/usr/bin/env bash
# CPU-only Fish adapter lifecycle checks. Loads no model, mounts no Docker socket, uses no GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${1:-spark}"
IMAGE="$(sed -n 's/^.*\(karspark\/fish-drama-3:[^ ]*\).*$/\1/p' "$ROOT/recipes/fish-drama-3/speech.yaml" | head -1)"
ssh "$HOST" 'mkdir -p ~/scratch/.fish-adapter-check'
tar -C "$ROOT/engines/fish-drama-3/tools" -cf - check_adapter.py | ssh "$HOST" 'tar -C ~/scratch/.fish-adapter-check -xf -'
ssh "$HOST" "docker run --rm --network none --memory 4g --memory-swap 4g \
  -v \"\$HOME/scratch/.fish-adapter-check:/checks:ro\" --entrypoint python $IMAGE /checks/check_adapter.py; \
  result=\$?; rm -rf ~/scratch/.fish-adapter-check; exit \$result"
