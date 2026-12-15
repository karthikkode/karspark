#!/usr/bin/env bash
# Prepare Flash-Next configurations for local review. Only deploy.sh can change Spark.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HIBANA=qwen3.8-flash:hibana-fast
HYBRID=qwen3.8-flash:hibana-nvfp4
ABLITERATED=qwen3.8-flash:hibana-nvfp4-abliterated

usage() {
  printf '%s\n' 'Usage:' \
    '  scripts/hibana-trial.sh prepare <deployed-git-ref> <new-bundle-dir> [hibana-fast|hibana-nvfp4|hibana-nvfp4-fp32|hibana-nvfp4-abliterated ...]' \
    '  scripts/hibana-trial.sh prepare-release <deployed-git-ref> <new-bundle-dir>' >&2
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

case "${1:-}" in
  prepare) [[ $# -ge 3 ]] || usage; prepare "$2" "$(realpath -m "$3")" "${@:4}" ;;
  prepare-release) [[ $# == 3 ]] || usage; prepare_release "$2" "$(realpath -m "$3")" ;;
  run|run-candidates|resume-candidates|promote|restore)
    echo "Live bundles retired. Commit the trial or revert on main and use scripts/deploy.sh (docs/standard.md)." >&2
    exit 2 ;;
  *) usage ;;
esac
