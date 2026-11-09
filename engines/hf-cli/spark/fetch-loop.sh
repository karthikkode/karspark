#!/usr/bin/env bash
# Runs ON THE SPARK (started detached by scripts/fetch-model.sh). Retries a pinned download in the
# karspark/hf-cli container until it completes. Gated repos use HF_TOKEN from ~/core/env.
# The retained legacy token file is read only as a fallback; no extra secret file is written.
#   fetch-loop.sh <name> <repo> <rev> <kind/name> [include-glob ...]
set -uo pipefail
NAME="$1"; REPO="$2"; REV="$3"; DEST="$4"; shift 4
INC=(); for g in "$@"; do INC+=(--include "$g"); done
H=~/engines/hf-cli
ENVF=()
HF_TOKEN="$(sed -n 's/^HF_TOKEN=//p' "$HOME/core/env" 2>/dev/null | head -1)"
if [ -z "$HF_TOKEN" ] && [ -s "$H/token" ]; then HF_TOKEN="$(tr -d '[:space:]' < "$H/token")"; fi
if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; ENVF=(-e HF_TOKEN); fi
# One download at a time: concurrent Xet downloads buffer GBs in RAM ahead of the writer, which on a
# unified-memory box eats the loaded model's headroom. Later fetches queue on this lock.
exec 9>"$H/.fetch.lock"; echo "queued: waiting for other downloads"; flock 9; echo "started $(date -u +%FT%TZ)"
for i in $(seq 1 50); do
  docker rm -f "$NAME" >/dev/null 2>&1
  # HARD RULE: model bytes live only in ~/models. No Xet chunk cache; staging is cleaned on success.
  docker run --rm --name "$NAME" --user "$(id -u):$(id -g)" "${ENVF[@]}" -e HF_XET_CHUNK_CACHE_SIZE_BYTES=0 \
    --memory "${KS_FETCH_MEM:-8g}" --memory-swap "${KS_FETCH_MEM:-8g}" \
    -v ~/models:/models -v "$H/cache:/tmp/.cache/huggingface" karspark/hf-cli:2.2.0-xet1.7.0 \
    download "$REPO" --revision "$REV" --local-dir "/models/$DEST" "${INC[@]}" && {
      printf '%s\n' "$REPO@$REV" > "$HOME/models/$DEST/HF_REVISION"
      rm -rf "$H/cache/xet" "$HOME/models/$DEST/.cache"; echo FETCH-OK; exit 0; }
  echo "retry $i"; sleep 20
done
echo FETCH-FAILED; exit 1
