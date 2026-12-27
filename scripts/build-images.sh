#!/usr/bin/env bash
# Build the deployment images on the Spark. Published tags are immutable.
#   scripts/build-images.sh [--tensorfold-mia | --studio-video | --fish-batch | --hibana | --hibana-nvfp4 | --hibana-nvfp4-abliterated | --hibana-nvfp4-cache | --hibana-deps | --vllm-looped] [ssh-host]
# The image switches select one image or fill its dependency cache.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_SELECTION=""
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --tensorfold-mia) BUILD_SELECTION=mia ;;
    --list) BUILD_SELECTION=list ;;
    --force) echo "Image tags are immutable. Bump the image revision and commit first." >&2; exit 2 ;;
    --studio-video) BUILD_SELECTION=studio-video ;;
    --fish-batch) BUILD_SELECTION=fish-batch ;;
    --hibana) BUILD_SELECTION=w3 ;;
    --hibana-nvfp4) BUILD_SELECTION=nvfp4 ;;
    --hibana-nvfp4-abliterated) BUILD_SELECTION=nvfp4-abliterated ;;
    --hibana-nvfp4-cache) BUILD_SELECTION=nvfp4-cache ;;
    --hibana-deps) BUILD_SELECTION=deps ;;
    --vllm-looped) BUILD_SELECTION=looped ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
HOST="${1:-spark}"
[[ $# -le 1 && "$HOST" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.@-]*$ ]] || { echo 'Invalid build arguments' >&2; exit 2; }
HIBANA_NVFP4_TAG=karspark/hibana-nvfp4:1.4.0-r2

# Inputs that must not be downloaded from the Spark (GitHub crawls at ~30 KB/s there): fetch on the laptop.
prefetch_core() {
  # core validates media params with the adapter's own graph builder, and installs from the uv lock.
  mkdir -p "$ROOT/core/.dl"
  cp "$ROOT/engines/comfyui/adapter/workflows.py" "$ROOT/core/.dl/workflows.py"
  (cd "$ROOT/core" && uv export --frozen --no-header --no-dev --no-emit-project --format requirements-txt -q |
    cmp - <(sed '/^#/d' requirements.txt)) || {
    echo "core/requirements.txt differs from uv.lock. Regenerate it and commit the change." >&2
    exit 1
  }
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

prefetch_rvm() {
  mkdir -p "$ROOT/engines/comfyui/.dl"
  local rev=53d74c6826735f01f4406b5ca9075eee27bec094
  local digest=dfc067a77e56bd88590264f7392a22328654acbabca8a2f9c66bcd4f3b107e1e
  local archive="$ROOT/engines/comfyui/.dl/rvm-$rev.tar.gz"
  if [[ ! -s "$archive" ]]; then
    curl --retry 2 -fsSL -o "$archive.part" "https://codeload.github.com/PeterL1n/RobustVideoMatting/tar.gz/$rev"
    printf '%s  %s\n' "$digest" "$archive.part" | sha256sum --status --check
    mv "$archive.part" "$archive"
  fi
  printf '%s  %s\n' "$digest" "$archive" | sha256sum --status --check
}

prefetch_ace_music() {
  local rev=73ec27d10620fcfb670c9ff6bc588b6a22bfd76e
  local digest=8c72115cb57ad843768c9123a1911d41e6e48cc17282a83ebc7852a3b30ae1e8
  local archive="$ROOT/engines/ace-music-v1-flash/.dl/ace.tar.gz"
  mkdir -p "$(dirname "$archive")"
  if [[ ! -s "$archive" ]]; then
    curl --retry 2 -fsSL -o "$archive.part" "https://codeload.github.com/ACE-Music/ACE-Music-V1-Flash/tar.gz/$rev"
    printf '%s  %s\n' "$digest" "$archive.part" | sha256sum --status --check
    mv "$archive.part" "$archive"
  fi
  printf '%s  %s\n' "$digest" "$archive" | sha256sum --status --check
}

prefetch_indicf5() {
  prefetch_ace_music
  local root="$ROOT/engines/indicf5" rev=fb652a96e508091045890dae5bb99fe511facbcf
  mkdir -p "$root/.dl"
  # Use only the inspected implementation from the installed pinned checkpoint.
  ssh "$HOST" "cd ~/models/audio/indicf5 && grep -Fxq ai4bharat/IndicF5@$rev HF_REVISION && tar -cf - README.md f5_tts/model/{backbones/dit,cfm,modules,utils}.py" |
    tar -C "$root/.dl" -xf -
  ssh "$HOST" 'cat ~/models/audio/indic-speak/vocos/model.py' > "$root/.dl/indic_decoder.py"
  (cd "$root/.dl" && sha256sum --check ../source.sha256)
  python3 "$root/fetch_runtime.py"
}

prefetch_studio() {
  prefetch_indic_asr
  prefetch_rvm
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

prefetch_mia() {
  local dir="$ROOT/engines/tensorfold-mia/.dl" rev=b08c3201e943558f85cfce5b90d933b53051b542
  mkdir -p "$dir"
  git init -q "$dir/source"
  git -C "$dir/source" fetch -q --depth 1 https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git "$rev"
  git -C "$dir/source" archive "$rev" scripts/config.sh zig/patches-upstream | tar -xf - -C "$dir"
  rm -rf "$dir/source"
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
}

prefetch_vllm_looped() {
  local dir="$ROOT/engines/vllm-looped" rev=f5a65e6eec17505dc26b862bc91209a13ab86bf5
  local digest=969fe319341a381cdc58fee5e8de03b76a15ed5874e32c44e5e9014d8fb82b60
  local archive="$dir/.dl/loopedqwen-next-$rev.tar.gz" work
  mkdir -p "$dir/.dl"
  if [[ ! -s "$archive" ]]; then
    curl --retry 2 -fsSL -o "$archive.part" "https://codeload.github.com/jasontitus/loopedqwen-next/tar.gz/$rev"
    printf '%s  %s\n' "$digest" "$archive.part" | sha256sum --status --check
    mv "$archive.part" "$archive"
  fi
  printf '%s  %s\n' "$digest" "$archive" | sha256sum --status --check
  work=$(mktemp -d)
  (
    trap 'rm -rf -- "$work"' EXIT
    tar -xzf "$archive" -C "$work" --strip-components=1
    git -C "$work" apply "$dir/pinned-plugin.patch"
    git -C "$work" apply "$dir/mtp.patch"
    cp "$dir/residual_vectors.py" "$work/vllm_looped_qwen4_exp/"
    uv build --wheel --no-python-downloads --build-constraints "$dir/build-constraints.txt" \
      --require-hashes --out-dir "$work/dist" "$work"
    mv "$work/dist/loopedqwen_next-0.1.0-py3-none-any.whl" "$dir/.dl/"
  )
}

stage_hibana_abliterated() {
  local dir="$ROOT/engines/hibana-abliterated/.dl" file path digest
  local upstream="https://raw.githubusercontent.com/SSHdotCodes/qwen-3.8-flash-next-pro6000/8e5be4440eeea37d31994b0845d1344201de7741"
  ssh "$HOST" "docker image inspect $HIBANA_NVFP4_TAG >/dev/null"
  mkdir -p "$dir"
  cp "$ROOT/engines/vllm-looped/residual_vectors.py" "$dir/pinned_residual_vectors.py"
  while read -r file path digest; do
    if [[ ! -s "$dir/$file" ]]; then
      curl --retry 2 -fsSL "$upstream/$path" -o "$dir/$file.part"
      printf '%s  %s\n' "$digest" "$dir/$file.part" | sha256sum --status --check
      mv "$dir/$file.part" "$dir/$file"
    fi
    printf '%s  %s\n' "$digest" "$dir/$file" | sha256sum --status --check
  done <<'PINS'
qf_moe.cu serve/qwenfast/qf_moe.cu 158649bd31de55e60bcb170ccd1ac491e691e579ef8e4e35857099c1a4a75d08
qf-LICENSE LICENSE cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
PINS
}

# tag | build context | prefetch fn | build args | optional build target
HIBANA_NVFP4_BUILD="$HIBANA_NVFP4_TAG|engines/hibana|prefetch_hibana||hibana-nvfp4"
HIBANA_ABLITERATED_BUILD="karspark/hibana-nvfp4-abliterated:1.4.0-r4|engines/hibana-abliterated|stage_hibana_abliterated||"
CORE_BUILD="karspark/core:0.1.0-r55|core|prefetch_core|"
COMFY_BASE_BUILD="karspark/comfyui:0.42.4-r28|engines/comfyui|prefetch_studio|"
COMFY_BUILD="karspark/comfyui:0.42.4-r36|engines|prefetch_indicf5|"
FISH_BUILD="karspark/fish-drama-3:3.0.0-r21|engines/fish-drama-3|prefetch_fish_drama3|"
MIA_BUILD="karspark/tensorfold-mia:1214-r1|engines/tensorfold-mia|prefetch_mia|"
IMAGES=(
  "$MIA_BUILD"
  "karspark/nano-gb10:1.70.0-r1|engines/nano-gb10||"
  "karspark/hf-cli:2.2.0-xet1.7.0|engines/hf-cli||"
  "$CORE_BUILD"
  "karspark/bench:4|bench||"
  "$COMFY_BASE_BUILD"
  "$COMFY_BUILD"
  "$FISH_BUILD"
  "karspark/vllm-salient:2026-10-14-77154ca6|engines/vllm-salient/upstream||BASE=vllm/vllm-openai@sha256:a7deff2c216def98c193352aca50fb03a2ee29231355b3033dc3789009f6d23e"
  "$HIBANA_NVFP4_BUILD"
  "$HIBANA_ABLITERATED_BUILD"
)
case "$BUILD_SELECTION" in
  mia) IMAGES=("$MIA_BUILD") ;;
  list) printf '%s\n' "${IMAGES[@]%%|*}"; exit 0 ;;
  studio-video) IMAGES=("$CORE_BUILD" "$COMFY_BASE_BUILD" "$COMFY_BUILD") ;;
  fish-batch) IMAGES=("$CORE_BUILD" "$FISH_BUILD") ;;
  w3|deps) IMAGES=("karspark/hibana:1.4.0-r3|engines/hibana|prefetch_hibana|") ;;
  nvfp4|nvfp4-cache) IMAGES=("$HIBANA_NVFP4_BUILD") ;;
  nvfp4-abliterated) IMAGES=("$HIBANA_NVFP4_BUILD" "$HIBANA_ABLITERATED_BUILD") ;;
  looped) IMAGES=("karspark/vllm-looped:0.34.0-r2|engines/vllm-looped|prefetch_vllm_looped|") ;;
esac

release_image() {
  case "$1" in
    karspark/tensorfold-mia:*|karspark/nano-gb10:*|karspark/core:*|karspark/comfyui:*|karspark/fish-drama-3:*|karspark/hibana-nvfp4:*|karspark/hibana-nvfp4-abliterated:*) return 0 ;;
    *) return 1 ;;  # non-release and experimental images get no provenance label
  esac
}

# deploy.sh supplies an archive. Give standalone builds of release images the
# same isolation from working files, ignored downloads and stale generated code.
for line in "${IMAGES[@]}"; do
  release_image "${line%%|*}" || continue
  if [[ -e "$ROOT/.git" ]]; then
    revision=$(git -C "$ROOT" rev-parse --verify HEAD)
    changes=$(git -C "$ROOT" status --porcelain --untracked-files=normal)
    [[ -z "$changes" ]] || { echo 'Commit changes before building release images.' >&2; exit 1; }
    archive=$(mktemp -d)
    trap 'rm -rf -- "$archive"' EXIT
    git -C "$ROOT" archive "$revision" | tar -C "$archive" -xf -
    ROOT="$archive"
  elif [[ ! ${KARSPARK_RELEASE_COMMIT:-} =~ ^[a-f0-9]{40}$ ]]; then
    echo 'Build release images from a clean Git checkout or scripts/deploy.sh.' >&2
    exit 1
  fi
  break
done

inspect_image() {
  ssh "$HOST" "set -e; id=\$(docker image ls -q --no-trunc '$1'); if test -n \"\$id\"; then
    docker image inspect -f '{{.Id}} {{with index .Config \"Labels\"}}{{with index . \"karspark.inputs\"}}{{.}}{{end}}{{end}}' '$1'
  fi"
}

for line in "${IMAGES[@]}"; do
  IFS='|' read -r tag ctx pre args target <<<"$line"
  cached=$(inspect_image "$tag")
  inputs=""
  if release_image "$tag"; then
    read -r image_id label <<<"$cached"
    inputs=$(python3 "$ROOT/scripts/image_inputs.py" "$tag" "$image_id" "$label")
  fi
  if [[ -n "$cached" ]]; then echo "have  $tag"; continue; fi
  echo "build $tag  <- $ctx"
  context_files=(.)
  [ -n "$pre" ] && "$pre"
  ba=""; for a in $args; do ba+=" --build-arg $a"; done
  [[ -n "$inputs" ]] && ba+=" --label karspark.inputs=$inputs"
  [[ -n "$target" ]] && ba+=" --target $target"
  [[ "$ctx" == engines/hibana-abliterated ]] && ba+=" --network=none"
  # Build from a directory on the Spark: a context streamed over ssh stdin stalls BuildKit's session.
  dir="scratch/.build-$(echo "$tag" | tr ':/' '__')"
  if [[ "$ctx" == engines ]]; then
    context_files=(ace-music-v1-flash/{Dockerfile,run.py,worker.py,.dl/ace.tar.gz} comfyui/adapter indicf5)
    ba+=" -f ~/$dir/ace-music-v1-flash/Dockerfile"
  fi
  tar_options=()
  if [[ "$ctx" == engines/hibana ]]; then
    tar_options+=(--exclude='*.whl' --exclude='*.whl.part')
  fi
  if [[ "$ctx" == engines/vllm-looped ]]; then
    tar_options+=(--exclude='*.tar.gz' --exclude='*.part')
  fi
  if [[ "$BUILD_SELECTION" == deps ]]; then
    dir+="-deps"
  fi
  ssh "$HOST" "rm -rf ~/$dir && mkdir -p ~/$dir"
  tar -C "$ROOT/$ctx" --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=tests \
    "${tar_options[@]}" -cf - "${context_files[@]}" | ssh "$HOST" "tar -C ~/$dir -xf -"
  if [[ "$BUILD_SELECTION" == deps ]]; then
    ssh "$HOST" "docker buildx build -q --target hibana-deps --output type=cacheonly ~/$dir >/dev/null && rm -rf ~/$dir"
  else
    ssh "$HOST" "docker build -q$ba -t $tag ~/$dir >/dev/null && rm -rf ~/$dir"
  fi
done

if [[ "$BUILD_SELECTION" == nvfp4-cache ]]; then
  ssh "$HOST" "bash -s -- '$HIBANA_NVFP4_TAG'" <<'REMOTE'
set -euo pipefail
image=$1
container=ks-qwen3.8-flash-hibana-nvfp4
if [[ $(docker inspect --format '{{.State.Running}}' "$container" 2>/dev/null || true) == true ]]; then
  echo 'Stop the hybrid through core before building into its shared kernel cache.' >&2
  exit 1
fi
available_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kib < 54 * 1024 * 1024 )); then
  echo 'Need 54 GiB available for the offline compiler and host headroom.' >&2
  exit 1
fi
mkdir -p "$HOME/engines/hibana/cache"
docker run --rm -i --name karspark-hibana-nvfp4-prewarm --pull never --runtime=runc --network none \
  --cpus=4 --memory=40g --memory-swap=40g --cap-drop ALL --security-opt=no-new-privileges \
  -v "$HOME/engines/hibana/cache:/root/.cache" \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e MAX_JOBS=2 \
  --entrypoint python "$image" -u - <<'PY'
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module

spec = gen_cutlass_fused_moe_sm120_module()
print(f'Preparing {spec.build_dir}', flush=True)
spec.build(verbose=True, need_lock=True)
if not spec.jit_library_path.is_file():
    raise SystemExit('FlashInfer library was not written to the kernel cache')
print(f'Cached {spec.jit_library_path}', flush=True)
PY
REMOTE
fi
