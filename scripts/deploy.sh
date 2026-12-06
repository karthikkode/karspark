#!/usr/bin/env bash
# Deploy karspark-core to the Spark. Everything runs in Docker: images are built from this repo
# (scripts/build-images.sh), the config (recipes/ + config/) is validated here first, then copied to
# ~/core/config. Restarting core does not unload models: engines run detached and core adopts them, except an
# engine whose recipe changed, which reloads.
#
#   scripts/deploy.sh [--cutover] [--validate-content] [--config-root DIR] [ssh-host]
#   scripts/deploy.sh --cleanup-only [ssh-host]
# --cleanup-only: install the cleanup helper and cron entry without changing core or the engines.
# --config-root: validate and install a staged config/ and recipes/ tree for an idle trial.
# --validate-content: deploy the unmeasured candidate specifically for approved co-resident validation.
# Normal deployment refuses a content profile not yet marked memory-validated in config/modes.yaml.
#
# --cutover: the one-time switch from the llama-swap gateway. Stopping the gateway stops every model it
# started (Flash-Next reloads, ~6 min), so deploy refuses to do it without this flag.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_ROOT="$ROOT"
CUTOVER=0
VALIDATE_CONTENT=0
CLEANUP_ONLY=0
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --cutover) CUTOVER=1 ;;
    --validate-content) VALIDATE_CONTENT=1 ;;
    --cleanup-only) CLEANUP_ONLY=1 ;;
    --config-root) CONFIG_ROOT="$(cd "${2:?--config-root needs a directory}" && pwd)"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
HOST="${1:-spark}"
if (( CLEANUP_ONLY )) && { (( CUTOVER || VALIDATE_CONTENT )) || [[ "$CONFIG_ROOT" != "$ROOT" ]]; }; then
  echo "--cleanup-only cannot be combined with a core deployment option" >&2
  exit 2
fi
IMAGE="$(sed -n 's/^.*\(karspark\/core:[^ ]*\).*$/\1/p' "$ROOT/core/karspark-core.service" | head -1)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

install_cleanup_schedule() {
  echo "== hourly Spark cleanup"
  ssh "$HOST" 'set -eu; systemctl is-active --quiet cron; mkdir -p "$HOME/bin";
    tmp=$(mktemp "$HOME/bin/.cleanup-job-artifacts.XXXXXX"); trap '\''rm -f "$tmp"'\'' EXIT;
    cat > "$tmp"; bash -n "$tmp"; chmod 755 "$tmp";
    mv -f -- "$tmp" "$HOME/bin/cleanup-job-artifacts"' < "$ROOT/spark-bin/cleanup-job-artifacts"
  if (( CLEANUP_ONLY )); then
    ssh "$HOST" 'env -i HOME="$HOME" PATH=/usr/bin:/bin "$HOME/bin/cleanup-job-artifacts" --check'
  fi
  ssh "$HOST" 'set -euo pipefail; export LC_ALL=C;
    if ! current=$(crontab -l 2>&1); then
      case "$current" in "no crontab for "*) current= ;; *) echo "$current" >&2; exit 1 ;; esac;
    fi;
    entry='\''40 * * * * "$HOME/bin/cleanup-job-artifacts" --scheduled # karspark-job-cleanup'\'';
    next=$( { if [ -n "$current" ]; then printf "%s\n" "$current" | sed '\''/ # karspark-job-cleanup$/d'\''; fi;
      printf "%s\n" "$entry"; } );
    if [ "$current" != "$next" ]; then printf "%s\n" "$next" | crontab -; fi;
    crontab -l | grep -Fx -- "$entry"'
}

echo "== validate config"
(cd "$ROOT/core" && uv run --quiet python -m karspark.config "$CONFIG_ROOT")

if ! (cd "$ROOT/core" && uv run --quiet python -c 'import sys,yaml; sys.exit(0 if yaml.safe_load(open(sys.argv[1])).get("content_memory_validated") is True else 1)' "$CONFIG_ROOT/config/modes.yaml"); then
  if (( ! VALIDATE_CONTENT )); then
    echo "content memory profile is not validated; normal deployment refused before any remote changes." >&2
    echo "After owner approval, use --validate-content for measurement, then record results before normal use." >&2
    exit 1
  fi
  echo "== candidate deployment for approved content-memory validation (not a validated release)"
fi

echo "== core tests"
(cd "$ROOT/core" && uv run --frozen pytest)
echo "== ComfyUI graph validation (CPU only, no Docker socket)"
"$ROOT/scripts/validate-comfy-graphs.sh" "$HOST"

if (( CLEANUP_ONLY )); then
  install_cleanup_schedule
  exit 0
fi

if ssh "$HOST" 'systemctl --user is-active --quiet karspark-gateway' && (( ! CUTOVER )); then
  echo "the llama-swap gateway is still running. Stopping it unloads its models (Flash-Next reloads, ~6 min)." >&2
  echo "re-run with --cutover when that is OK." >&2
  exit 1
fi

ssh "$HOST" 'mkdir -p ~/bin ~/models ~/engines ~/core/config ~/data ~/scratch ~/.config/systemd/user'

echo "== images"
"$ROOT/scripts/build-images.sh" "$HOST"
echo "== Fish adapter lifecycle validation (CPU only, no model or Docker socket)"
"$ROOT/scripts/validate-fish-adapter.sh" "$HOST"
echo "== transcription adapter lifecycle validation (CPU only, no model or Docker socket)"
"$ROOT/scripts/validate-transcription.sh" "$HOST"
echo "== speaker-similarity parity and lifecycle validation (CPU only, no weights or Docker socket)"
"$ROOT/scripts/validate-speaker.sh" "$HOST"

echo "== helpers -> ~/bin"
scp -q "$ROOT/spark-bin/spark-status" "$HOST:bin/spark-status"
ssh "$HOST" 'chmod +x ~/bin/spark-status'
install_cleanup_schedule

echo "== engine files -> ~/engines/<engine>/"
for d in "$ROOT"/engines/*/spark; do
  [ -d "$d" ] || continue
  e="$(basename "$(dirname "$d")")"
  ssh "$HOST" "mkdir -p ~/engines/$e"
  tar -C "$d" -cf - . | ssh "$HOST" "tar -C ~/engines/$e -xf -"
  echo "   $e"
done

echo "== secrets (~/core/env, never printed)"
# First run: a new key-hashing pepper; the existing API key moves over from the gateway (it becomes the
# owner key `karthik-coding`), or a new one is generated.
ssh "$HOST" 'test -s ~/core/env || { umask 077; {
    printf "KARSPARK_KEY_PEPPER=%s\n" "$(head -c 48 /dev/urandom | base64 | tr -d "/+=")"
    if [ -s ~/gateway/env ]; then grep "^KARSPARK_API_KEY=" ~/gateway/env
    else printf "KARSPARK_API_KEY=sk-ks-%s\n" "$(head -c 36 /dev/urandom | base64 | tr -d "/+=")"; fi
  } > ~/core/env; echo "   created ~/core/env"; }; chmod 600 ~/core/env'

echo "== config -> ~/core/config"
mkdir -p "$TMP/config"
(cd "$CONFIG_ROOT" && tar -cf - config recipes/*/*.yaml) | tar -C "$TMP/config" -xf -
ssh "$HOST" 'rm -rf ~/core/config.new && mkdir -p ~/core/config.new'
tar -C "$TMP/config" -cf - . | ssh "$HOST" 'tar -C ~/core/config.new -xf -'
if [[ "$CONFIG_ROOT" != "$ROOT" ]]; then
  echo "== check trial is idle"
  ssh "$HOST" "sed -n 's/^KARSPARK_API_KEY=/Authorization: Bearer /p' ~/core/env | curl -fsS -m 10 -H @- http://127.0.0.1:8080/v1/status" |
    python3 -c 'import json,sys; s=json.load(sys.stdin); m=s["mode"]; busy=s["running_jobs"] or s["text_streams"] or s["queued"]["total"] or m["switching"] or m["pending"] or m["text_grace"]; sys.exit("core is busy; staged configuration was not installed" if busy else 0)'
fi
CHANGED=$(ssh "$HOST" 'if diff -rq ~/core/config.new ~/core/config >/dev/null 2>&1; then rm -rf ~/core/config.new; echo 0;
  else rm -rf ~/core/config && mv ~/core/config.new ~/core/config; echo 1; fi')
(( CHANGED )) && echo "   config updated" || echo "   config unchanged"

if (( CUTOVER )); then
  echo "== cutover: stopping the llama-swap gateway (its models stop with it)"
  ssh "$HOST" 'systemctl --user disable --now karspark-gateway 2>/dev/null || true; rm -f ~/.config/systemd/user/karspark-gateway.service; systemctl --user daemon-reload'
fi

echo "== unit"
# A restart during a mode switch loses the switch target: core comes back to the saved mode and reloads it
# (2026-10-24: a deploy mid-switch to creative reloaded Flash-Next). Wait for a running switch to finish.
for i in $(seq 1 120); do
  sw="$(ssh "$HOST" 'curl -s -m5 localhost:8080/health' | python3 -c 'import json,sys; print(json.load(sys.stdin).get("switching") or "")' 2>/dev/null || true)"
  [ -z "$sw" ] && break
  (( i == 1 )) && echo "   a mode switch to $sw is running; waiting for it before restarting core"
  sleep 10
done
if [ -n "$sw" ]; then
  echo "mode switch to $sw is still running; refusing to restart core" >&2
  exit 1
fi
scp -q "$ROOT/core/karspark-core.service" "$HOST:core/karspark-core.service.new"
ssh "$HOST" "unit=~/.config/systemd/user/karspark-core.service
  if cmp -s ~/core/karspark-core.service.new \$unit && [ $CHANGED = 0 ] \
     && [ \"\$(docker inspect -f '{{.Config.Image}}' karspark-core 2>/dev/null)\" = $IMAGE ]; then
    rm ~/core/karspark-core.service.new
    systemctl --user is-active --quiet karspark-core || systemctl --user start karspark-core
  else
    mv ~/core/karspark-core.service.new \$unit
    systemctl --user daemon-reload && systemctl --user enable karspark-core >/dev/null 2>&1
    systemctl --user restart karspark-core; echo '   core (re)started (engines adopted; any whose recipe changed reloads)'
  fi
  for i in \$(seq 1 30); do curl -s -o /dev/null -m2 localhost:8080/health && break; sleep 1; done
  systemctl --user is-active karspark-core"

echo "deployed:"
ssh "$HOST" 'curl -s -m5 localhost:8080/health; echo'
