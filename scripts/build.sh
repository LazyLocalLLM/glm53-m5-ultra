#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cache=${GLM_CACHE_DIR:-"${HOME}/.cache/glm53-m5-ultra"}
url=${ENGINE_UPSTREAM:-https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit.git}
base=7446f691692717e07dfaa238c275f1e5bdc62ad0
tree=5c226061d67bbb65d6267a1f080e8b984ca15c93

if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--source-only" ]; }; then
    echo "Usage: build.sh [--source-only]" >&2
    exit 2
fi

mkdir -p "$cache"
src=$(mktemp -d "$cache/source.XXXXXX")
trap 'rm -rf "$src"' EXIT

git -C "$src" init -q
git -C "$src" fetch -q --depth 1 "$url" "$base"
git -C "$src" checkout -q --detach FETCH_HEAD
git -C "$src" apply --index "$root/engine/opt-v8b.patch"

actual=$(git -C "$src" write-tree --prefix=zig/)
test "$actual" = "$tree" || { echo "Engine source tree mismatch: got $actual expected $tree" >&2; exit 1; }
echo "Verified opt-v8b Zig source tree $actual"

mkdir -p "$cache/tools"
cp "$src/glm53/tools/merge_mtp_head.py" "$cache/tools/"

if [ "${1:-}" = "--source-only" ]; then
    exit 0
fi

zig=${ZIG:-zig}
test "$("$zig" version)" = "0.17.0" || { echo "Install Zig 0.17.0" >&2; exit 1; }

prefix="$cache/build-opt-v8b"
artifact=native/bin/tensorfold-native
(cd "$src" && "$zig" build native -j1 --prefix "$prefix")
test -x "$prefix/$artifact"
shasum -a 256 "$prefix/$artifact" | cut -d ' ' -f 1 > "$prefix/opt-v8b.sha256"
echo "Built $prefix/$artifact ($(cat "$prefix/opt-v8b.sha256"))"
