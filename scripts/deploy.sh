#!/usr/bin/env bash
# Deploy karspark-core to the Spark. Everything runs in Docker: images are built from this repo
# (scripts/build-images.sh), the config (recipes/ + config/) is validated here first, then copied to
# ~/core/config. Restarting core does not unload models: engines run detached and core adopts them, except an
# engine whose recipe changed, which reloads.
#
#   scripts/deploy.sh [--cutover] [--validate-content] [--config-root DIR [--wait-idle]] [ssh-host]
#   scripts/deploy.sh --cleanup-only [ssh-host]
# --cleanup-only: install the cleanup helper and cron entry without changing core or the engines.
# --config-root: validate and install a staged config/ and recipes/ tree for an idle trial.
# --wait-idle: wait up to 30 minutes for healthy, idle content mode before installing the staged config.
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
WAIT_IDLE=0
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --cutover) CUTOVER=1 ;;
    --validate-content) VALIDATE_CONTENT=1 ;;
    --cleanup-only) CLEANUP_ONLY=1 ;;
    --config-root) CONFIG_ROOT="$(cd "${2:?--config-root needs a directory}" && pwd)"; shift ;;
    --wait-idle) WAIT_IDLE=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
HOST="${1:-spark}"
if (( WAIT_IDLE )) && [[ "$CONFIG_ROOT" == "$ROOT" ]]; then
  echo "--wait-idle requires a separate --config-root directory" >&2
  exit 2
fi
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

trial_idle_status() {
  local status
  if ! status=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=1 "$HOST" \
      'set -o pipefail; sed -n "s/^KARSPARK_API_KEY=/Authorization: Bearer /p" ~/core/env | curl -fsS -m 5 -H @- http://127.0.0.1:8080/v1/status'); then
    echo "could not read owner status; staged configuration was not installed" >&2
    return 1
  fi
  python3 -c '
import json, sys

try:
    status = json.load(sys.stdin)
    mode = status["mode"]
    queued = status["queued"]["total"]
    running, streams = status["running_jobs"], status["text_streams"]
    busy = running or streams or queued or mode["switching"] or mode["pending"] or mode["text_grace"]
    if status["you"]["tier"] != "owner" or type(queued) is not int or queued < 0:
        raise ValueError
    if not isinstance(running, list) or not isinstance(streams, list):
        raise ValueError
    blocked = mode["gpu_blocked_engines"] or mode["switch_error"]
    in_content = mode["current"] == "content"
    ready = {engine["recipe"] for engine in status["engines"] if engine["state"] == "ready"}
except (KeyError, TypeError, ValueError):
    sys.exit("invalid owner status; staged configuration was not installed")

if blocked:
    sys.exit("core reports a blocked engine or mode switch error; staged configuration was not installed")
if busy or (sys.argv[1] == "1" and not in_content):
    sys.exit(75)
if sys.argv[1] == "1" and not {"fish-drama-3:speech", "comfyui:comfy"} <= ready:
    sys.exit("content engines are not ready; staged configuration was not installed")
' "$WAIT_IDLE" <<< "$status"
}

wait_for_trial_idle() {
  local deadline=$((SECONDS + 1800)) remaining rc announced=0
  while true; do
    if trial_idle_status; then return 0; else rc=$?; fi
    if (( rc != 75 )); then return "$rc"; fi
    if (( ! WAIT_IDLE )); then
      echo "core is busy; staged configuration was not installed" >&2
      return 1
    fi
    remaining=$((deadline - SECONDS))
    if (( remaining <= 0 )); then break; fi
    if (( ! announced )); then
      echo "   waiting up to 30 minutes for idle content mode"
      announced=1
    fi
    sleep "$((remaining < 5 ? remaining : 5))"
    if (( SECONDS >= deadline )); then break; fi
  done
  echo "timed out waiting for idle content mode; staged configuration was not installed" >&2
  return 1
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
echo "== studio video encoding and checkpoint checks (CPU only)"
"$ROOT/scripts/validate-studio-video.sh" "$HOST"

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
  if (( WAIT_IDLE )); then
    scp -q "$ROOT/core/karspark-core.service" "$HOST:core/karspark-core.service.new"
  fi
  echo "== check trial is idle"
  wait_for_trial_idle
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
if (( ! WAIT_IDLE )); then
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
fi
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
