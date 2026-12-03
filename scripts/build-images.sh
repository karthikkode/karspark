#!/usr/bin/env bash
# Build the deployment images on the Spark from this repo (skips ones already present).
#   scripts/build-images.sh [--force] [--hibana | --hibana-deps] [ssh-host]
# --hibana builds just the experimental Flash-Next image. --hibana-deps fills the dependency cache.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FORCE=0
HIBANA=0
HIBANA_DEPS=0
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --force) FORCE=1 ;;
    --hibana) HIBANA=1 ;;
    --hibana-deps) HIBANA=1; HIBANA_DEPS=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
HOST="${1:-spark}"

# Inputs that must not be downloaded from the Spark (GitHub crawls at ~30 KB/s there): fetch on the laptop.
prefetch_core() {
  # core validates media params with the adapter's own graph builder, and installs from the uv lock.
  mkdir -p "$ROOT/core/.dl"
  cp "$ROOT/engines/comfyui/adapter/workflows.py" "$ROOT/core/.dl/workflows.py"
  (cd "$ROOT/core" && uv export --no-dev --no-emit-project --format requirements-txt -q > requirements.txt)
}

prefetch_comfyui() {
  local f="$ROOT/engines/comfyui/.dl/comfyui.tar.gz" tag=v0.42.4 sha=3f438ca69f3d0efc5f748de055daeea9ba26ee50
  if [ ! -s "$f" ]; then
    mkdir -p "$ROOT/engines/comfyui/.dl"
    curl -fsSL -o "$f" "https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/$sha"
  fi
  # the tarball's top dir is named after the commit, which proves what we fetched
  local top; top="$(tar -tzf "$f" 2>/dev/null | head -1 || true)"
  [ "$top" = "ComfyUI-$sha/" ] || { echo "comfyui tarball is not commit $sha" >&2; exit 1; }
}

prefetch_indextts() {
  prefetch_comfyui
  local f="$ROOT/engines/comfyui/.dl/indextts.tar.gz" sha=d9e41aac89fd00b3d71497fddb287b7f24613712
  [ -s "$f" ] || curl -fsSL -o "$f" "https://codeload.github.com/index-tts/index-tts/tar.gz/$sha"
  local top; top="$(tar -tzf "$f" 2>/dev/null | head -1 || true)"
  [ "$top" = "index-tts-$sha/" ] || { echo "index-tts tarball is not commit $sha" >&2; exit 1; }
}

prefetch_indic_asr() {
  prefetch_indextts
  local rev=e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537
  local dir="$ROOT/engines/comfyui/.dl/indic-transcribe-core"
  # Weights/source must first be fetched at the approved revision through fetch-model.sh.
  # This build only copies small source/licence files; it never initiates a model download.
  ssh "$HOST" "test \"\$(cat ~/models/audio/indic-transcribe-core/HF_REVISION 2>/dev/null)\" = bodhan-ai/indic-transcribe-core@$rev" \
    || { echo "Fetch the approved pinned Indic-Transcribe Core checkpoint before building this candidate." >&2; exit 1; }
  mkdir -p "$dir"
  scp -q "$HOST:models/audio/indic-transcribe-core/*.py" "$dir/"
  local f
  for f in Bodhan_AI_Open_Model_License.md indic-open-license.md README.md HF_REVISION; do
    scp -q "$HOST:models/audio/indic-transcribe-core/$f" "$dir/$f"
  done
}

prefetch_fish_drama3() {
  local dir="$ROOT/engines/fish-drama-3" sha=0f8a12e8a651062fdee9c33a894bdccd3a8513f1
  local archive="$dir/.dl/fish-speech-$sha.tar.gz"
  mkdir -p "$dir/.dl" "$dir/upstream"
  if [ ! -s "$archive" ]; then
    curl --retry 2 -fsSL -o "$archive.part" "https://codeload.github.com/fishaudio/fish-speech/tar.gz/$sha"
    mv "$archive.part" "$archive"
  fi
  local top
  top="$(tar -tzf "$archive" | sed -n '1p')"
  [ "$top" = "fish-speech-$sha/" ] || { echo "unexpected Fish Speech source revision" >&2; exit 1; }
  tar -xzf "$archive" -C "$dir/upstream" --strip-components=1 \
    "$top"pyproject.toml "$top"uv.lock "$top"README.md "$top"fish_speech "$top"tools
}

prefetch_hibana() {
  local dir="$ROOT/engines/hibana/.dl" repo name sha archive top
  mkdir -p "$dir"
  while read -r repo name sha; do
    archive="$dir/$name-$sha.tar.gz"
    if [ ! -s "$archive" ]; then
      curl --retry 2 -fsSL -o "$archive.part" "https://codeload.github.com/$repo/tar.gz/$sha"
      mv "$archive.part" "$archive"
    fi
    top=$(tar -tzf "$archive" | sed -n '1p')
    [ "$top" = "${repo##*/}-$sha/" ] || { echo "unexpected $name source revision" >&2; exit 1; }
  done <<'PINS'
sharar-project/hibana hibana d474b74d5a892b2cd1cc8fc50cb17946e2a539bb
prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast ultrafast cb6380455a368ba9d68faea9a3582fa046fa5f5d
PINS

  (( ! HIBANA_DEPS )) || return 0

  # uv's locked GitHub release download repeatedly timed out on the Spark. Keep partial bytes on the
  # laptop and verify the exact locked wheel before sending the build context.
  local wheel=flashinfer_jit_cache-0.6.17+cu130-cp39-abi3-manylinux_2_28_aarch64.whl
  local digest=889c1a1c98a22881035c2508d458f1552750151e37b70ea6f578c54816f0b4b1
  if [ ! -s "$dir/$wheel" ]; then
    local attempt
    for attempt in 1 2 3 4; do
      if curl --fail --location --silent --show-error --continue-at - --connect-timeout 20 \
        --speed-limit 16384 --speed-time 120 --output "$dir/$wheel.part" \
        "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.17/$wheel"; then
        break
      fi
      [ "$attempt" != 4 ] || { echo "could not fetch the locked FlashInfer wheel" >&2; exit 1; }
    done
    printf '%s  %s\n' "$digest" "$dir/$wheel.part" | sha256sum --check --status
    mv "$dir/$wheel.part" "$dir/$wheel"
  fi
  printf '%s  %s\n' "$digest" "$dir/$wheel" | sha256sum --check --status
}

# tag | build context | prefetch fn | build args
IMAGES=(
  "karspark/hf-cli:2.2.0-xet1.7.0|engines/hf-cli||"
  "karspark/core:0.1.0-r38|core|prefetch_core|"
  "karspark/bench:4|bench||"
  "karspark/comfyui:0.42.4-r21|engines/comfyui|prefetch_indic_asr|"
  "karspark/fish-drama-3:3.0.0-r14|engines/fish-drama-3|prefetch_fish_drama3|"
  "karspark/vllm-salient:2026-10-14-77154ca6|engines/vllm-salient/upstream||BASE=vllm/vllm-openai@sha256:a7deff2c216def98c193352aca50fb03a2ee29231355b3033dc3789009f6d23e"
)
if (( HIBANA )); then
  IMAGES=("karspark/hibana:1.4.0-r2|engines/hibana|prefetch_hibana|")
fi
for line in "${IMAGES[@]}"; do
  IFS='|' read -r tag ctx pre args <<<"$line"
  if (( ! FORCE )) && ssh "$HOST" "docker image inspect $tag >/dev/null 2>&1"; then echo "have  $tag"; continue; fi
  echo "build $tag  <- $ctx"
  [ -n "$pre" ] && "$pre"
  ba=""; for a in $args; do ba+=" --build-arg $a"; done
  # Build from a directory on the Spark: a context streamed over ssh stdin stalls BuildKit's session.
  dir="scratch/.build-$(echo "$tag" | tr ':/' '__')"
  tar_options=()
  if (( HIBANA_DEPS )); then
    dir+="-deps"
    tar_options+=(--exclude='*.whl' --exclude='*.whl.part')
  fi
  ssh "$HOST" "rm -rf ~/$dir && mkdir -p ~/$dir"
  tar -C "$ROOT/$ctx" --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=tests \
    "${tar_options[@]}" -cf - . | ssh "$HOST" "tar -C ~/$dir -xf -"
  if (( HIBANA_DEPS )); then
    ssh "$HOST" "docker buildx build -q --target hibana-deps --output type=cacheonly ~/$dir >/dev/null && rm -rf ~/$dir"
  else
    ssh "$HOST" "docker build -q$ba -t $tag ~/$dir >/dev/null && rm -rf ~/$dir"
  fi
done
