#!/usr/bin/env bash
set -euo pipefail
source /opt/mia/scripts/config.sh
checkout() {
    git init -q "$1"
    git -C "$1" fetch -q --depth 1 "$2" "$3"
    git -C "$1" checkout -q --detach FETCH_HEAD
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
}
checkout /ref "$TF_REPO" "$REF_TF_REV"
checkout /tmp/patches "$REF_RECIPE_REPO" "$REF_PATCHES_REV"
for patch in 0001-spark-stack-060 0002-deepseek-v41-family 0003-dsv41-literal-added-tokens; do
    git -C /ref apply --whitespace=nowarn "/tmp/patches/patches/$patch.patch"
done
checkout /tmp/tools "$REF_RECIPE_REPO" "$REF_RECIPE_REV"
mv /tmp/tools/engine/zig/tools/zig /tools
rm -rf /tmp/tools /tmp/patches /ref/.git
