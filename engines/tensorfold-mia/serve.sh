#!/usr/bin/env bash
# Adapted from Mia's prepare-tp1, generate_assets and start scripts.
# No host daemon, nested Docker, credentials or downloads.
set -euo pipefail
export MODEL_DIR=/model TP=1
source /opt/mia/scripts/config.sh
grep -Fxq "$MODEL_REPO@79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0" /model/HF_REVISION
grep -Fxq "$ENGRAM_ID@$ENGRAM_REVISION" /source/HF_REVISION
dsv41_engine_env flags
export "${flags[@]}" TF_TP_RANK=0 TF_TP_DEVICE=0
if [[ ! -f /engram/.complete ]]; then
    (cd /source && sha256sum -c /model/external_engram.sha256)
    mkdir -p /engram/staging
    tf-dsv41-engram-pack pack /source /engram/staging --rank 0 --world 1
    for file in engram-l{1,14}-r0of1.bin; do
        test -s "/engram/staging/$file"
    done
    mv /engram/staging/* /engram/
    touch /engram/.complete
fi
for file in engram-l{1,14}-r0of1.bin; do test -s "/engram/$file"; done
if [[ ! -f /assets/.complete ]]; then
    mkdir -p /assets/aot
    tf-dsv41-token-map --tokenizer /model/tokenizer.json --config /model/config.json --output /assets/engram-token-map.bin
    PYTHONPATH=/ref/src python3 /tools/dsv41_rope_tables.py --config /model/config.json --rows "$((CONTEXT + 2048))" --out /assets/rope.bin
    python3 /tools/triton_fill.py sigs --py /ref/src --out /assets/sigs.json
    tf-dsv41-assets aot-needs /assets/sigs.json /assets/needs-r0.json
    python3 /tools/triton_fill.py compile --py /ref/src --needs /assets/needs-r0.json \
        --options /tools/dsv41_triton_options.json --arch 121 --have /assets/aot --out /assets/aot
    test -s /assets/aot/aot.json
    touch /assets/.complete
fi
args=(--host 0.0.0.0 --port 8000 --name deepseek-v4.1-flash --context "$CONTEXT"
      --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS" --reasoning-effort "$REASONING_EFFORT")
if [[ "$DRAFTS" == 0 ]]; then args+=(--no-drafts); fi
exec tensorfold-dsv41 serve /model "${args[@]}"
