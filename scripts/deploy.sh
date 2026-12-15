#!/usr/bin/env bash
# The only release entry point. See docs/standard.md.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
case "${1:-}" in
  --help|-h)
    cat <<'HELP'
scripts/deploy.sh --check [spark]            Compare committed main, receipt and running service (read-only)
scripts/deploy.sh --verify [spark]           Run all CPU checks and compare with live, without installing
scripts/deploy.sh --record-current [spark]   Verify and record an already matching service, no restart
scripts/deploy.sh --cleanup-only [spark]     Update just the cleanup helper and schedule
scripts/deploy.sh [--validate-content] --allow-restart [--allow-reload] [--wait-idle] [spark]
Get owner approval before any restart, model reload or live validation. See docs/standard.md.
HELP
    exit 0 ;;
esac
[[ $(git symbolic-ref --quiet --short HEAD) == main ]] || {
  echo 'Use the main checkout. Feature branches cannot publish releases.' >&2; exit 1; }
commit=$(git rev-parse --verify HEAD)
changes=$(git status --porcelain --untracked-files=all)
if [[ -n "$changes" ]]; then
  if [[ ${1:-} == --check && ( $# == 1 || ( $# == 2 && $2 != -* ) ) ]]; then
    echo "Local edits excluded. Comparing committed main only." >&2
  else
    echo "Deployment requires a clean main, including the index and untracked files." >&2
    exit 1
  fi
fi
[[ -z ${KARSPARK_COMFY_CHECK_IMAGE:-} ]] || {
  echo 'A release cannot override its validation image.' >&2; exit 1; }
echo "== main $commit"
# No ignored files, generated caches or subsequent edits can enter the test/build/upload tree.
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
git archive "$commit" | tar -xf - -C "$tmp"
cd "$tmp"
unset PYTHONPATH UV_PROJECT_ENVIRONMENT PYTEST_ADDOPTS PYTEST_PLUGINS
export KARSPARK_RELEASE_COMMIT="$commit"
uv run --project core --locked --quiet python -u scripts/release.py "$ROOT" "$@"
