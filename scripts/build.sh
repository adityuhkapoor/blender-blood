#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BLOOD_BIN="${BLOOD_BIN:-blood}"

if ! command -v "$BLOOD_BIN" >/dev/null 2>&1; then
    if [ -x "$HOME/.blood/bin/blood" ]; then
        BLOOD_BIN="$HOME/.blood/bin/blood"
    else
        echo "error: Blood compiler not found on PATH (or ~/.blood/bin/blood)" >&2
        exit 1
    fi
fi

mkdir -p "$ROOT/build"
cd "$ROOT"

echo "==> Typechecking blender-blood..."
"$BLOOD_BIN" check

echo "==> Building blender-blood (Blood --opt 3, BLOOD_CPU=native)..."
BLOOD_CPU="${BLOOD_CPU:-native}" "$BLOOD_BIN" build --opt 3 -o "$ROOT/build/blender-blood"

echo "==> Built: $ROOT/build/blender-blood"
ls -lh "$ROOT/build/blender-blood"
"$ROOT/build/blender-blood" --version
