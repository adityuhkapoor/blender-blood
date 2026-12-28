#!/usr/bin/env bash
set -euo pipefail

# Cross-compile-checks all C shims & backends against Windows x86_64 via MinGW-w64.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CC_WIN="${MINGW_CC:-x86_64-w64-mingw32-gcc}"

if ! command -v "$CC_WIN" >/dev/null 2>&1; then
    echo "error: $CC_WIN not found on PATH (install mingw-w64)" >&2
    exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$ROOT"
echo "==> Cross-compile checking Windows x86_64 C sources with $CC_WIN..."
for src in c/sys_shim.c c/render_mt.c c/gpu_backend.c; do
    base="$(basename "$src" .c)"
    "$CC_WIN" -O3 -Wall -Wextra -Werror -Ic -c "$src" -o "$TMP/${base}.obj"
    echo "  OK: $src -> ${base}.obj"
done
echo "==> Windows x86_64 C cross-compile check PASSED (0 warnings)"
