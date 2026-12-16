#!/usr/bin/env bash
# Immutable candidate image, CPU-only, no code mounted over it and no writable model path.
set -euo pipefail
[[ ${2:-} =~ ^sha256:[0-9a-f]{64}$ ]] || exit 2
ssh "$1" "docker run --rm --pull never --network none --runtime runc --cpus 4 --memory 10g --memory-swap 10g \
  -v ~/models/audio/indicf5:/models/audio/indicf5:ro -v ~/models/audio/vocos-mel-24khz:/models/audio/vocos-mel-24khz:ro \
  -v ~/models/audio:/models/audio:ro -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=2 -w /opt/indicf5 --entrypoint sh $2 \
  -c 'venv/bin/python test_discrete.py && venv/bin/python test_backend.py --require-model && venv/bin/python -m unittest -v test_worker'"
