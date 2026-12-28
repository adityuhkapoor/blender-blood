#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$ROOT/build/blender-blood}"
if [ ! -x "$BIN" ]; then "$ROOT/scripts/build.sh"; fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

now_ms() {
    perl -MTime::HiRes=time -e 'printf "%.0f\n", time()*1000'
}

reduce_mesh() {
    "$BIN" decimate "$TMP/source.glb" "$TMP/reduced.glb" --target-tris 4000 --silhouette 8
}

# Bake a generic sequence before timing, with a different scale at each frame.
"$BIN" demo "$TMP/source.glb" --shape torus --rings 64 --sectors 128
"$BIN" demo "$TMP/joint.glb" --shape sphere --rings 32 --sectors 48
reduce_mesh
poses=()
stationary=()
for i in {1..39}; do
    "$BIN" convert "$TMP/reduced.glb" "$TMP/frame$i.glb" --scale "1.$((100 + i))"
    "$BIN" convert "$TMP/joint.glb" "$TMP/joint$i.glb" --scale "0.$((100 + i * 10))"
    poses+=("$TMP/frame$i.glb" --against "$TMP/joint$i.glb")
    stationary+=("$TMP/reduced.glb" --against "$TMP/joint$i.glb")
done

measure() {
    local name="$1" start reduced done_ms
    shift
    start="$(now_ms)"
    reduce_mesh
    reduced="$(now_ms)"
    "$BIN" sweep "$@" --clearance 0.03 --views 12 --size 128 --strict >"$TMP/report.json"
    done_ms="$(now_ms)"
    [ "$(grep -o '"covered_pixels"' "$TMP/report.json" | wc -l)" -eq 468 ]
    printf '%s, QEM %d ms, 39 x 12 sweep %d ms, combined %d ms\n' "$name" \
        "$((reduced-start))" "$((done_ms-reduced))" "$((done_ms-start))"
}

measure 'Baked surfaces and obstacles' "${poses[@]}"
measure 'Fixed surface and baked obstacles' "${stationary[@]}"
