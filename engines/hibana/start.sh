#!/usr/bin/env bash
set -euo pipefail

require_checkpoint() {
    local revision_file="$1/HF_REVISION"
    if [[ ! -r "$revision_file" ]] || [[ "$(cat "$revision_file")" != "$2" ]]; then
        echo "hibana: expected $2 in $revision_file; fetch the pinned checkpoint first" >&2
        exit 2
    fi
}

base_repo=RadixArk/Qwen3.8-Flash-Next-NVFP4
base_rev=7b719225242aacd3dbd3f9407468c2ee9a9d2594
require_checkpoint /model/base "$base_repo@$base_rev"
require_checkpoint /model/w3 'yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad@5c4c62a62853caebea8cedda7fbed952efa1effe'
require_checkpoint /model/draft 'prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head@cd86f87746e3bd7a44404a5e12e541646cff82c5'

# The pinned loader expects the HF snapshot layout. Expose the offline local-dir
# mount at that path without copying weights or using a persistent HF cache.
export HIBANA_RESULTS=/run/hibana
export HIBANA_HF_CACHE=$HIBANA_RESULTS/hf
snapshot_parent="$HIBANA_HF_CACHE/models--${base_repo//\//--}/snapshots"
mkdir -p "$snapshot_parent"
ln -sfnT /model/base "$snapshot_parent/$base_rev"
export HIBANA_FLASHNEXT_CACHE=$HIBANA_HF_CACHE
export HIBANA_W3_CHECKPOINT=/model/w3 HF_HUB_OFFLINE=1

# Core publishes the port on host loopback and supervises this foreground process.
export HOST=0.0.0.0 PORT=8000 PROFILE=fast TUNING=v1.1 PROPOSER=mtp
export PARALLEL="${PARALLEL:-4}" CONTEXT="${CONTEXT:-262144}" SSD=off
export HIBANA_VISION=1 HIBANA_LOG_REQUESTS=1
exec bash /opt/ultrafast/tools/serve.sh
