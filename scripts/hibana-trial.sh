#!/usr/bin/env bash
# Stage Flash-Next configurations locally and benchmark them sequentially through core.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HIBANA=qwen3.8-flash:hibana-fast
HYBRID=qwen3.8-flash:hibana-nvfp4
ABLITERATED=qwen3.8-flash:hibana-nvfp4-abliterated

usage() {
  printf '%s\n' 'Usage:' \
    '  scripts/hibana-trial.sh prepare <deployed-git-ref> <new-bundle-dir> [hibana-fast|hibana-nvfp4|hibana-nvfp4-fp32|hibana-nvfp4-abliterated ...]' \
    '  scripts/hibana-trial.sh prepare-release <deployed-git-ref> <new-bundle-dir>' \
    '  scripts/hibana-trial.sh run <bundle-dir> <ssh-host> -- <benchmark-command> [args...]' \
    '  scripts/hibana-trial.sh run-candidates <bundle-dir> <ssh-host> -- <benchmark-command> [args...]' \
    '  scripts/hibana-trial.sh resume-candidates <bundle-dir> <ssh-host> -- <benchmark-command> [args...]' \
    '  scripts/hibana-trial.sh promote <release-bundle-dir> <ssh-host> -- <validation-command> [args...]' \
    '  scripts/hibana-trial.sh restore <bundle-dir> <ssh-host>' >&2
  exit 2
}

load_variants() {
  local variant previous
  VARIANTS=()
  for variant in "$@"; do
    case "$variant" in
      hibana-fast|hibana-nvfp4|hibana-nvfp4-fp32|hibana-nvfp4-abliterated) ;;
      *) usage ;;
    esac
    for previous in "${VARIANTS[@]}"; do
      if [[ "$previous" == "qwen3.8-flash:$variant" ]]; then
        echo "duplicate trial variant: $variant" >&2
        return 1
      fi
    done
    VARIANTS+=("qwen3.8-flash:$variant")
  done
}

trial_dir() {
  local bundle="$1" index="$2"
  if (( index == 0 )); then
    printf '%s/trial\n' "$bundle"
  else
    printf '%s/trial-%s\n' "$bundle" "${VARIANTS[index]#*:}"
  fi
}

stage_baseline() {
  local revision="$1" bundle="$2" recipe_files=()
  revision=$(git -C "$ROOT" rev-parse --verify "$revision^{commit}")
  mapfile -t recipe_files < <(git -C "$ROOT" ls-tree -r --name-only "$revision" -- recipes |
    rg '^recipes/[^/]+/[^/]+\.yaml$')
  mkdir "$bundle"
  mkdir "$bundle/baseline"
  git -C "$ROOT" archive "$revision" config "${recipe_files[@]}" | tar -C "$bundle/baseline" -xf -
  printf '%s\n' "$revision" > "$bundle/revision"
  (cd "$ROOT/core" && uv run --frozen --quiet python -m karspark.config "$(realpath "$bundle/baseline")")
}

configured_text_recipe() {
  (cd "$ROOT/core" && uv run --frozen --quiet python - "$1/config/modes.yaml" <<'PY'
from pathlib import Path
import sys
import yaml

engine, = yaml.safe_load(Path(sys.argv[1]).read_text())["modes"]["text"]["engines"]
print(engine)
PY
  )
}

prepare() {
  local revision="$1" bundle="$2" trial recipe index base_text
  shift 2
  (( $# )) || set -- "${HIBANA#*:}"
  load_variants "$@"
  for recipe in "${VARIANTS[@]}"; do
    test -f "$ROOT/recipes/${recipe/:/\/}.yaml"
  done
  stage_baseline "$revision" "$bundle"
  base_text=$(configured_text_recipe "$bundle/baseline")
  printf '%s\n' "$@" > "$bundle/variants"
  for index in "${!VARIANTS[@]}"; do
    trial=$(trial_dir "$bundle" "$index")
    cp -a "$bundle/baseline" "$trial"
    # A restart must still know the outgoing recipe so core can stop its container.
    for recipe in "${VARIANTS[@]}"; do
      cp "$ROOT/recipes/${recipe/:/\/}.yaml" "$trial/recipes/${recipe/:/\/}.yaml"
    done
    python3 - "$trial/config/modes.yaml" "$base_text" "${VARIANTS[index]}" <<'PY'
from pathlib import Path
import sys

path, old, new = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
original = path.read_text()
line = f'    engines: ["{old}"]'
if original.splitlines().count(line) != 1:
    sys.exit(f'{path}: expected exactly one mode with {old} as the sole engine')
path.write_text(original.replace(line, f'    engines: ["{new}"]'))
PY
    (cd "$ROOT/core" && uv run --frozen --quiet python -m karspark.config "$(realpath "$trial")")
  done
}

prepare_release() {
  local revision="$1" bundle="$2" recipe
  stage_baseline "$revision" "$bundle"
  mkdir "$bundle/trial"
  (cd "$ROOT" && tar -cf - config recipes/*/*.yaml) | tar -C "$bundle/trial" -xf -
  (cd "$ROOT/core" && uv run --frozen --quiet python -m karspark.config "$(realpath "$bundle/trial")")
  recipe=$(configured_text_recipe "$bundle/trial")
  if [[ "$recipe" != "$HYBRID" && "$recipe" != "$ABLITERATED" ]]; then
    echo "the release must select $HYBRID or $ABLITERATED in text mode" >&2
    return 1
  fi
  printf '%s\n' "${recipe#*:}" > "$bundle/variants"
  touch "$bundle/release"
}

remote() {
  ssh -o ConnectTimeout=10 "$HOST" "$@"
}

# Secrets stay on the Spark and are passed to curl through stdin.
core_status() {
  remote "sed -n 's/^KARSPARK_API_KEY=/Authorization: Bearer /p' ~/core/env | curl -fsS -m 10 -H @- http://127.0.0.1:8080/v1/status"
}

request_mode() {
  local mode="$1"
  remote "sed -n 's/^KARSPARK_API_KEY=/Authorization: Bearer /p' ~/core/env | curl -fsS -m 10 -H @- -H 'Content-Type: application/json' -d '{\"mode\":\"$mode\"}' http://127.0.0.1:8080/v1/mode" || return
  printf '\n'
}

read -r -d '' CONFIG_DIGEST <<'PY' || true
from hashlib import sha256
from pathlib import Path
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'core/config'
if not root.is_dir():
    sys.exit('core config directory is missing')
digest = sha256()
for path in sorted(root.rglob('*')):
    if path.is_file():
        digest.update(str(path.relative_to(root)).encode() + b'\0')
        digest.update(sha256(path.read_bytes()).digest())
print(digest.hexdigest())
PY

live_digest() {
  remote 'python3 -' <<< "$CONFIG_DIGEST"
}

read -r -d '' CHECK_STATUS <<'PY' || true
import json
import sys

status = json.load(sys.stdin)
mode = status['mode']
engines = {e['recipe']: e for e in status['engines']}
operation, *args = sys.argv[1:]
if operation in ('idle', 'drained'):
    jobs, streams, queued = len(status['running_jobs']), len(status['text_streams']), status['queued']['total']
    if jobs or streams or mode['switching'] or mode['text_grace']:
        sys.exit(1)
    if mode['pending']:
        failed = (mode['switch_error'] or {}).get('mode') == mode['pending']['mode']
        if not (operation == 'drained' and failed):
            sys.exit(1)
        print('failed-pending')
        sys.exit(0)
    if queued and operation == 'idle':
        sys.exit(1)
    print(mode['current'])
elif operation == 'ready':
    target, *recipes = args
    if mode['switch_error'] and mode['switch_error']['mode'] == target:
        sys.exit(2)
    if mode['current'] != target or mode['switching']:
        sys.exit(1)
    if any(engines.get(recipe, {}).get('state') != 'ready' for recipe in recipes):
        sys.exit(1)
    print(json.dumps({'mode': target, 'engines': [engines[r] for r in recipes], 'resources': status['resources']}))
elif operation == 'settled':
    if mode['switch_error'] and mode['switch_error']['mode'] == args[0]:
        sys.exit(2)
    if mode['switching']:
        sys.exit(1)
    print(mode['current'])
elif operation == 'hibana-stopped':
    if any(engines.get(recipe, {}).get('state') != 'stopped' for recipe in args):
        sys.exit(1)
PY

wait_status() {
  local seconds="$1" status result
  shift
  local deadline=$((SECONDS + seconds))
  while (( SECONDS < deadline )); do
    if status=$(core_status); then
      if python3 -c "$CHECK_STATUS" "$@" <<< "$status"; then
        return 0
      else
        result=$?
        if (( result == 2 )); then
          echo "core reported a failed mode switch ($*)" >&2
          return 1
        fi
      fi
    fi
    sleep 5
  done
  echo "timed out waiting for core ($*)" >&2
  return 1
}

switch_to() {
  local condition="$1" mode="$2" state
  shift 2
  echo "== waiting for active work before selecting $mode"
  state=$(wait_status 600 "$condition") || return
  request_mode "$mode" || return
  if [[ "$state" == failed-pending ]]; then
    # A same-mode recovery may leave the failed target pending. Replace it while content recovers.
    request_mode "$mode" || return
  fi
  observe "$mode" "$@"
}

observe() {
  wait_status 3900 ready "$@" | tee -a "$BUNDLE/observations.jsonl"
}

runtime_id() {
  local recipe="$1" line running label container image
  line=$(remote "docker inspect -f '{{.State.Running}} {{index .Config.Labels \"karspark.recipe\"}} {{.Id}} {{.Image}}' ks-${recipe/:/-}") || return
  read -r running label container image <<< "$line"
  if [[ "$running" != true || "$label" != "$recipe" || ! "$container" =~ ^[0-9a-f]{64}$ || ! "$image" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "could not verify the running container for $recipe" >&2
    return 1
  fi
  printf '%s %s\n' "$container" "$image"
}

benchmark() {
  local recipe="$1" runtime after
  shift
  runtime=$(runtime_id "$recipe") || return
  printf '%s %s\n' "$recipe" "$runtime" | tee -a "$BUNDLE/runtimes.txt"
  KARSPARK_BENCH_RECIPE_ID="$recipe" KARSPARK_BENCH_HOST="$HOST" "$@" || return
  observe text "$recipe" || return
  after=$(runtime_id "$recipe") || return
  if [[ "$runtime" != "$after" ]]; then
    echo "$recipe restarted during the benchmark" >&2
    return 1
  fi
}

restore() {
  local prior live digest
  prior=$(cat "$BUNDLE/prior-mode") || return
  [[ "$prior" == content || "$prior" == text ]] || return 1
  live=$(live_digest) || return
  for digest in "${TRIAL_DIGESTS[@]}"; do
    [[ "$live" == "$digest" ]] || continue
    # The baseline config may omit Hibana. Let core stop it while it still owns that recipe.
    switch_to drained content fish-drama-3:speech comfyui:comfy || return
    wait_status 30 hibana-stopped "${VARIANTS[@]}" || return
    wait_status 600 idle >/dev/null || return
    "$ROOT/scripts/deploy.sh" --config-root "$BUNDLE/baseline" "$HOST" || return
    live=$(live_digest) || return
    break
  done
  if [[ "$live" != "$BASE_DIGEST" ]]; then
    echo "live config matches neither staged profile; refusing to overwrite it" >&2
    return 1
  fi
  if [[ "$prior" == text ]]; then
    switch_to idle text "$BASE_TEXT" || return
  else
    switch_to drained content fish-drama-3:speech comfyui:comfy || return
  fi
  mv "$BUNDLE/prior-mode" "$BUNDLE/restored-mode" || return
  echo "== restored baseline config and $prior mode"
}

finish() {
  local result=$?
  trap - EXIT
  if ! restore; then
    printf 'Restore needs attention. Retry with %s restore %q %q\n' "$0" "$BUNDLE" "$HOST" >&2
    exit 1
  fi
  exit "$result"
}

run() {
  local live prior image current index trial recipe previous_digest
  if [[ "$ACTION" == resume-candidates ]]; then
    prior=$(cat "$BUNDLE/prior-mode") || return
    [[ "$prior" == content || "$prior" == text ]] || return 1
  elif [[ -e "$BUNDLE/prior-mode" ]]; then
    echo "an earlier trial needs restore first: $BUNDLE" >&2
    return 1
  fi
  live=$(live_digest)
  if [[ "$live" != "$BASE_DIGEST" ]]; then
    echo "live config differs from the staged baseline; nothing was changed" >&2
    return 1
  fi
  for recipe in "${VARIANTS[@]}"; do
    image=$(sed -nE 's/^[[:space:]]*(karspark\/(hibana[-a-z0-9]*|vllm-looped):[a-zA-Z0-9._-]+)[[:space:]]*$/\1/p' "$BUNDLE/trial/recipes/${recipe/:/\/}.yaml")
    if [[ ! "$image" =~ ^karspark/(hibana[-a-z0-9]*|vllm-looped):[a-zA-Z0-9._-]+$ ]]; then
      echo "could not identify the image for $recipe" >&2
      return 1
    fi
    remote "docker image inspect $image >/dev/null" || {
      echo "build $image on the Spark before starting the trial" >&2
      return 1
    }
    if [[ "$image" == karspark/hibana-nvfp4:* || "$image" == karspark/hibana-nvfp4-abliterated:* ]] && ! remote 'test -s ~/engines/hibana/cache/flashinfer/0.6.17/121a/cached_ops/fused_moe_120/fused_moe_120.so'; then
      echo 'Build the hybrid kernel cache with scripts/build-images.sh --hibana-nvfp4-cache before the trial.' >&2
      return 1
    fi
  done
  if [[ "$ACTION" == resume-candidates ]]; then
    wait_status 600 idle >/dev/null
  else
    prior=$(wait_status 600 idle)
    [[ "$prior" == content || "$prior" == text ]] || return 1
    printf '%s\n' "$prior" > "$BUNDLE/prior-mode"
  fi
  trap finish EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  if [[ "$ACTION" == run ]]; then
    switch_to idle text "$BASE_TEXT"
    benchmark "$BASE_TEXT" "$@"
  fi
  previous_digest="$BASE_DIGEST"
  for index in "${!VARIANTS[@]}"; do
    recipe=${VARIANTS[index]}
    trial=$(trial_dir "$BUNDLE" "$index")
    wait_status 600 idle >/dev/null
    if [[ "$(live_digest)" != "$previous_digest" ]]; then
      echo "live config changed during the benchmark" >&2
      return 1
    fi
    "$ROOT/scripts/deploy.sh" --config-root "$trial" "$HOST"
    [[ "$(live_digest)" == "${TRIAL_DIGESTS[index]}" ]]
    current=$(wait_status 3900 settled text)
    if [[ "$current" == text ]]; then
      observe text "$recipe"
    else
      switch_to idle text "$recipe"
    fi
    benchmark "$recipe" "$@"
    previous_digest=${TRIAL_DIGESTS[index]}
  done
  if [[ "$ACTION" == promote ]]; then
    if [[ "$prior" == content ]]; then
      switch_to drained content fish-drama-3:speech comfyui:comfy
      wait_status 30 hibana-stopped "${VARIANTS[@]}"
    fi
    [[ "$(live_digest)" == "$previous_digest" ]]
    mv "$BUNDLE/prior-mode" "$BUNDLE/promoted-from-mode"
    trap - EXIT INT TERM
    echo "== promoted ${VARIANTS[0]} as the text recipe and returned to $prior mode"
  fi
}

ACTION="${1:-}"
case "$ACTION" in
  prepare) [[ $# -ge 3 ]] || usage; prepare "$2" "$(realpath -m "$3")" "${@:4}"; exit ;;
  prepare-release) [[ $# == 3 ]] || usage; prepare_release "$2" "$(realpath -m "$3")"; exit ;;
  run|run-candidates|resume-candidates|promote|restore) [[ $# -ge 3 ]] || usage ;;
  *) usage ;;
esac
BUNDLE="$(realpath "$2")"
HOST="$3"
[[ "$HOST" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.@-]*$ ]] || usage
BASE_DIGEST=$(python3 - "$BUNDLE/baseline" <<< "$CONFIG_DIGEST")
BASE_TEXT=$(configured_text_recipe "$BUNDLE/baseline")
if [[ -f "$BUNDLE/variants" ]]; then
  mapfile -t staged_variants < "$BUNDLE/variants"
  (( ${#staged_variants[@]} )) || usage
  load_variants "${staged_variants[@]}"
else
  load_variants "${HIBANA#*:}"
fi
if [[ "$ACTION" == promote ]]; then
    [[ -f "$BUNDLE/release" && ${#VARIANTS[@]} == 1 ]] || usage
    [[ ${VARIANTS[0]} == "$HYBRID" || ${VARIANTS[0]} == "$ABLITERATED" ]] || usage
    [[ "$(configured_text_recipe "$BUNDLE/trial")" == "${VARIANTS[0]}" ]] || usage
fi
TRIAL_DIGESTS=()
for index in "${!VARIANTS[@]}"; do
  TRIAL_DIGESTS+=("$(python3 - "$(trial_dir "$BUNDLE" "$index")" <<< "$CONFIG_DIGEST")")
done
exec 9> "$BUNDLE/lock"
flock -n 9 || { echo "another trial or restore is using $BUNDLE" >&2; exit 1; }
if [[ "$ACTION" != restore ]]; then
  [[ $# -ge 5 && "$4" == -- ]] || usage
  shift 4
  run "$@"
else
  [[ $# == 3 ]] || usage
  restore
fi
