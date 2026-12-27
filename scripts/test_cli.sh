#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$ROOT/build/blender-blood}"

if [ ! -x "$BIN" ]; then
    "$ROOT/scripts/build.sh"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASS=0
fail() {
    echo "FAIL: $*" >&2
    exit 1
}
pass() {
    PASS=$((PASS + 1))
    echo "  PASS: $1"
}

echo "==> Running blender-blood CLI end-to-end tests..."

# 1. --version and --help and info
"$BIN" --version | grep -q "blender-blood" || fail "--version output"
pass "--version"

"$BIN" --help | grep -q "turntable" || fail "--help output"
pass "--help"

"$BIN" info | grep -q "formats:" || fail "info output"
pass "info"

# 2. Generate demo GLB sphere & inspect/audit
"$BIN" demo "$TMP/sphere.glb" --shape sphere --rings 24 --sectors 36
[ -s "$TMP/sphere.glb" ] || fail "demo sphere.glb empty"
"$BIN" inspect "$TMP/sphere.glb" | grep -q '"is_watertight": true' || fail "sphere watertight check"
pass "demo + inspect sphere.glb"

# 3. Budget audit pass & fail exit codes
"$BIN" audit "$TMP/sphere.glb" --max-tris 5000 | grep -q '"budget_passed": true' || fail "audit budget pass"
pass "audit --max-tris pass (exit 0)"

set +e
"$BIN" audit "$TMP/sphere.glb" --max-tris 100 > "$TMP/audit_fail.json"
RC=$?
set -e
[ "$RC" -eq 1 ] || fail "expected exit 1 on budget violation, got $RC"
grep -q '"budget_passed": false' "$TMP/audit_fail.json" || fail "audit_fail json"
pass "audit --max-tris violation (exit 1)"

# 4. Multi-format conversion pipeline: GLB -> OBJ -> STL -> PLY -> GLB with transforms
"$BIN" convert "$TMP/sphere.glb" "$TMP/sphere.obj" --scale 2.0 --ground --recompute-normals
"$BIN" convert "$TMP/sphere.obj" "$TMP/sphere.stl" --center
"$BIN" convert "$TMP/sphere.stl" "$TMP/sphere.ply" --flip-winding
"$BIN" convert "$TMP/sphere.ply" "$TMP/roundtrip.glb"
"$BIN" inspect "$TMP/roundtrip.glb" | grep -q '"format": "glb"' || fail "roundtrip glb inspect"
pass "convert pipeline GLB -> OBJ -> STL -> PLY -> GLB"

# 5. QEM Decimation & multi-LOD batch generation
"$BIN" decimate "$TMP/sphere.glb" "$TMP/sphere_dec.glb" --target-tris 400
DEC_TRIS="$("$BIN" inspect "$TMP/sphere_dec.glb" | grep '"triangles"' | sed 's/[^0-9]//g')"
[ "$DEC_TRIS" -le 450 ] && [ "$DEC_TRIS" -ge 300 ] || fail "decimated tris out of range: $DEC_TRIS"
pass "decimate QEM (--target-tris 400 -> $DEC_TRIS tris)"

"$BIN" lod "$TMP/sphere.glb" "$TMP/asset" --lods 0.5,0.25,0.1 --format glb | grep -q "asset_lod3.glb" || fail "lod output"
[ -s "$TMP/asset_lod1.glb" ] && [ -s "$TMP/asset_lod2.glb" ] && [ -s "$TMP/asset_lod3.glb" ] || fail "lod files missing"
pass "multi-LOD batch generation"

# 6. Headless PBR + Shadow + SSAO Render & Turnaround Contact Sheet PNGs
"$BIN" render "$TMP/sphere.glb" "$TMP/shot.png" --width 256 --height 256 --angle 35 --elevation 20
[ -s "$TMP/shot.png" ] || fail "render shot.png empty"
head -c 8 "$TMP/shot.png" | xxd -p | grep -qi "89504e470d0a1a0a" || fail "shot.png invalid PNG magic"
pass "headless render PNG"

"$BIN" turntable "$TMP/sphere.glb" "$TMP/sheet.png" --width 192 --height 192 --views 4
[ -s "$TMP/sheet.png" ] || fail "turntable sheet.png empty"
head -c 8 "$TMP/sheet.png" | xxd -p | grep -qi "89504e470d0a1a0a" || fail "sheet.png invalid PNG magic"
pass "4-view turnaround contact-sheet PNG"

# 7. Negative / Corrupt fixtures must fail cleanly with non-zero exit
printf "NOT_A_VALID_GLB_CORRUPT_DATA" > "$TMP/bad.glb"
set +e
"$BIN" inspect "$TMP/bad.glb" >/dev/null 2>&1
RC_BAD=$?
set -e
[ "$RC_BAD" -ne 0 ] || fail "expected non-zero on corrupt glb"
pass "negative fixture: corrupt .glb rejected"

printf "CORRUPT_BLEND_BYTES" > "$TMP/bad.blend"
set +e
"$BIN" inspect "$TMP/bad.blend" >/dev/null 2>&1
RC_BAD_BLEND=$?
set -e
[ "$RC_BAD_BLEND" -ne 0 ] || fail "expected non-zero on corrupt blend"
pass "negative fixture: corrupt .blend rejected"

set +e
"$BIN" inspect "$TMP/does_not_exist.obj" >/dev/null 2>&1
RC_MISSING=$?
set -e
[ "$RC_MISSING" -ne 0 ] || fail "expected non-zero on missing file"
pass "negative fixture: missing file rejected"

# 8. Safe pre-run execv fallback test with fake upstream Blender binary
cat > "$TMP/fake_blender.sh" << 'EOF'
#!/usr/bin/env bash
echo "FAKE_UPSTREAM_BLENDER ARGS: $*"
exit 42
EOF
chmod +x "$TMP/fake_blender.sh"

set +e
OUT_FB="$(BLENDER_BLOOD_REAL_BIN="$TMP/fake_blender.sh" "$BIN" -b "$TMP/fake.blend" -P "$TMP/script.py" -- --custom 1)"
RC_FB=$?
set -e
[ "$RC_FB" -eq 42 ] || fail "expected exit 42 from fallback binary, got $RC_FB"
echo "$OUT_FB" | grep -q "FAKE_UPSTREAM_BLENDER ARGS: -b $TMP/fake.blend -P $TMP/script.py -- --custom 1" || fail "fallback argv mismatch: $OUT_FB"
pass "safe pre-run execv fallback preserves exact argv and exit code"

echo "==> ALL $PASS CLI E2E TESTS PASSED!"
