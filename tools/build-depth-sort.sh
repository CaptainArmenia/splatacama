#!/bin/sh
# Builds src/splats/depthSort.c into src/splats/depthSortCore.ts. Needs uv, which fetches the Zig compiler
set -e
cd "$(dirname "$0")/../src/splats"
out=$(mktemp -d)
uv run -q --with ziglang==0.15.2 python -m ziglang cc -target wasm32-freestanding -mcpu=generic+simd128+bulk_memory -O3 -ffast-math \
  -nostdlib -Wl,--no-entry -Wl,--import-memory -Wl,--strip-all -Wl,--export=__heap_base -Wl,-z,stack-size=16384 -o "$out/sort.wasm" depthSort.c
{
  echo "// depthSort.c, built by tools/build-depth-sort.sh"
  echo "export const DEPTH_SORT_CORE = '$(base64 < "$out/sort.wasm" | tr -d '\n')';"
} > depthSortCore.ts
wc -c "$out/sort.wasm"
rm -r "$out"
