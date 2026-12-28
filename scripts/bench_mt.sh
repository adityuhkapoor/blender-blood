#!/usr/bin/env bash
set -euo pipefail

# Benchmarks multi-threaded BVH path-trace scaling (1, 2, 4, 8, and all logical cores).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$ROOT/build/blender-blood}"

if [ ! -x "$BIN" ]; then
    "$ROOT/scripts/build.sh"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

W="${W:-512}"
H="${H:-512}"
SPP="${SPP:-24}"
BOUNCES="${BOUNCES:-3}"

"$BIN" demo "$TMP/sphere.glb" --shape sphere --rings 64 --sectors 128 >/dev/null
MAX_CPUS="$("$BIN" gpu-info --json | sed -E 's/.*"cpu_threads":([0-9]+).*/\1/')"

echo "==> Multi-core BVH path-trace benchmark (${W}x${H}, ${SPP} spp, ${BOUNCES} bounces, 16384 tris, max=${MAX_CPUS} threads)"
"$BIN" gpu-info --json
BASE_MS=""
for T in 1 2 4 8 "$MAX_CPUS"; do
    # Avoid duplicate line if MAX_CPUS is already in the list
    if [ "$T" = "$MAX_CPUS" ] && { [ "$T" = "1" ] || [ "$T" = "2" ] || [ "$T" = "4" ] || [ "$T" = "8" ]; }; then
        continue
    fi
    if [ "$T" -gt "$MAX_CPUS" ]; then
        continue
    fi
    OUT="$("$BIN" mt-render "$TMP/sphere.glb" "$TMP/out_${T}.png" --width "$W" --height "$H" --samples "$SPP" --bounces "$BOUNCES" --threads "$T" --gpu cpu --timing)"
    MS="$(echo "$OUT" | sed -E 's/.*"elapsed_ms":([0-9]+).*/\1/')"
    if [ -z "$BASE_MS" ]; then
        BASE_MS="$MS"
    fi
    SPEEDUP="$(awk "BEGIN { if ($MS > 0) printf \"%.2fx\", $BASE_MS / $MS; else print \"inf\" }")"
    printf "  threads=%2s  elapsed=%5sms  speedup=%s\n" "$T" "$MS" "$SPEEDUP"
done
