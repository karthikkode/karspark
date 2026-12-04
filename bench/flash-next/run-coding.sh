#!/usr/bin/env bash
# Collect coding responses from the active core recipe. Grading runs separately on the local machine.
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
if (( $# >= 3 )) && [[ $2 != --* ]]; then
  host=$1 recipe=$2 out=$3
  shift 3
elif (( $# >= 1 )) && [[ -n ${KARSPARK_BENCH_HOST:-} && -n ${KARSPARK_BENCH_RECIPE_ID:-} ]]; then
  host=$KARSPARK_BENCH_HOST recipe=$KARSPARK_BENCH_RECIPE_ID
  out="$1/${recipe/:/-}-coding.json"
  shift
else
  printf '%s\n' "Usage: $0 <ssh-host> <recipe-id> <local-result.json> [--max-tokens N] [--timeout N]" >&2
  exit 2
fi

[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && $recipe =~ ^[a-z0-9][a-z0-9.-]*:[a-z0-9][a-z0-9.-]*$ ]] || {
  printf '%s\n' 'Expected an SSH alias and a model:recipe ID.' >&2
  exit 2
}
flags=()
while (( $# )); do
  case $1 in
    --max-tokens|--timeout)
      [[ ${2:-} =~ ^[0-9]+$ ]] || { printf 'Expected a number after %s\n' "$1" >&2; exit 2; }
      flags+=("$1" "$2")
      shift 2
      ;;
    *) printf '%s\n' 'Unexpected coding benchmark flag.' >&2; exit 2 ;;
  esac
done
if [[ -e $out || -L $out ]]; then
  printf '%s\n' 'The result file already exists. Choose a new path.' >&2
  exit 2
fi
mkdir -p -- "$(dirname -- "$out")"
local_tmp=$(mktemp "$(dirname -- "$out")/.flash-coding-result.XXXXXXXX")
remote=''
cleanup() {
  rm -f -- "$local_tmp"
  if [[ -n $remote ]]; then
    printf -v remote_cleanup '%q ' bash -s -- "$remote"
    ssh -- "$host" "$remote_cleanup" >/dev/null <<'REMOTE_CLEANUP' || printf 'Could not remove %s on %s\n' "$remote" "$host" >&2
set -euo pipefail
workspace=$1
[[ $(dirname -- "$workspace") == "$HOME/scratch" && ${workspace##*/} == flash-coding-bench.???????? ]]
[[ -d $workspace && -O $workspace && ! -L $workspace ]]
rm -rf -- "$workspace"
REMOTE_CLEANUP
  fi
}
trap cleanup EXIT

staging=$(ssh -- "$host" 'mkdir -p "$HOME/scratch" && mktemp -d "$HOME/scratch/flash-coding-bench.XXXXXXXX"')
if [[ ! $staging =~ ^/[a-zA-Z0-9._/-]+/scratch/flash-coding-bench\.[a-zA-Z0-9]{8}$ ]]; then
  printf '%s\n' 'Could not obtain a coding benchmark staging directory on Spark.' >&2
  exit 1
fi
remote=$staging
scp -q -- "$here/coding.py" "$here/coding_cases.py" "$here/bakeoff.py" "$here/cases.py" "$host:$remote/"

printf -v launcher '%q ' bash -s -- "$remote" "$recipe" "${flags[@]}"
run_status=0
ssh -- "$host" "$launcher" <<'REMOTE' || run_status=$?
set -euo pipefail
workspace=$1 recipe=$2
shift 2
mkdir -p -- "$workspace/results"
docker run --rm --pull never --network host --user "$(id -u):$(id -g)" \
  --env-file <(grep '^KARSPARK_API_KEY=' "$HOME/core/env") \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$workspace:/flash-next:ro" -v "$workspace/results:/bench/results" \
  --entrypoint python3 karspark/bench:4 /flash-next/coding.py run --recipe "$recipe" \
  --out /bench/results/result.json "$@"
REMOTE

if scp -q -- "$host:$remote/results/result.json" "$local_tmp"; then
  ln -- "$local_tmp" "$out"
  printf 'Coding benchmark JSON saved to %s\n' "$out"
else
  printf '%s\n' 'The benchmark produced no retrievable result JSON.' >&2
  (( run_status )) || run_status=1
fi
exit "$run_status"
