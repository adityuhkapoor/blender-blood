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
export HOME="$TMP/home"
mkdir -p "$HOME"
unset BLOOD_FALLBACK_REASON BLENDER_BLOOD_PASSTHROUGH BLOOD_ALLOW_UPSTREAM BLOOD_USAGE_LOG
export BLENDER_BLOOD_REAL_BIN="$TMP/fake_blender.sh"
LOG="$HOME/.local/state/blood-usage.jsonl"
HINT="gh pr list -R adityuhkapoor/blender-blood"

# Automatic silent fallback on -P/--python must FAIL LOUDLY with exit 1
set +e
OUT_FB="$("$BIN" -b "$TMP/fake.blend" -P "$TMP/script.py" -- --custom 1 2>"$TMP/err")"
RC_FB=$?
set -e
[ "$RC_FB" -eq 1 ] || fail "expected exit 1 on blocked automatic fallback, got $RC_FB"
[ -z "$OUT_FB" ] || fail "upstream binary ran unexpectedly: $OUT_FB"
grep -Fq "automatic fallback to upstream Blender is disabled" "$TMP/err" || fail "missing disabled fallback message"
grep -Fq "blender-blood build" "$TMP/err" || fail "missing native command guidance"
grep -Fq "BLOOD_ALLOW_UPSTREAM=1" "$TMP/err" || fail "missing opt-in env guidance"
grep -Fq "$HINT" "$TMP/err" || fail "missing PR hint"
[ ! -f "$LOG" ] || fail "blocked fallback must not write usage log"
pass "automatic Python/bpy fallback fails loudly with exit 1 and native guidance"

# Explicit opt-in gates: BLOOD_ALLOW_UPSTREAM=1, BLENDER_BLOOD_PASSTHROUGH=1, --allow-upstream all require BLOOD_FALLBACK_REASON
if "$BIN" --allow-upstream --version >"$TMP/out" 2>"$TMP/err"; then fail "ungated bypass"; fi
grep -q BLOOD_FALLBACK_REASON "$TMP/err" || fail "missing bypass guidance"
if BLOOD_FALLBACK_REASON=" " BLENDER_BLOOD_PASSTHROUGH=1 "$BIN" --version >"$TMP/out" 2>"$TMP/err"; then fail "ungated passthrough"; fi
grep -q BLOOD_FALLBACK_REASON "$TMP/err" || fail "blank passthrough reason"
if BLOOD_ALLOW_UPSTREAM=1 "$BIN" -P "$TMP/script.py" >"$TMP/out" 2>"$TMP/err"; then fail "ungated BLOOD_ALLOW_UPSTREAM"; fi
grep -q BLOOD_FALLBACK_REASON "$TMP/err" || fail "missing BLOOD_ALLOW_UPSTREAM reason guidance"

set +e
OUT_FB="$(BLOOD_ALLOW_UPSTREAM=1 BLOOD_FALLBACK_REASON='upstream comparison' "$BIN" -b "$TMP/fake.blend" -P "$TMP/script.py" -- --custom 1 2>"$TMP/err")"
RC_FB=$?
set -e
[ "$RC_FB" -eq 42 ] || fail "expected exit 42 from opted-in fallback binary, got $RC_FB"
echo "$OUT_FB" | grep -q "FAKE_UPSTREAM_BLENDER ARGS: -b $TMP/fake.blend -P $TMP/script.py -- --custom 1" || fail "fallback argv mismatch: $OUT_FB"
grep -Fq 'Python/bpy' "$LOG" || fail "missing Python/bpy summary"
if grep -Eq 'script.py|custom|fake.blend' "$LOG"; then fail "raw arguments in log"; fi
pass "BLOOD_ALLOW_UPSTREAM=1 preserves exact argv/exit and logs only summary"

set +e
OUT_FB="$(BLOOD_FALLBACK_REASON='test "quoted"' "$BIN" --allow-upstream --version 2>"$TMP/err")"
RC_FB=$?
set -e
[ "$RC_FB" -eq 42 ] && [ "$OUT_FB" = "FAKE_UPSTREAM_BLENDER ARGS: --version" ] || fail "explicit bypass argv/status"
[ "$(wc -l < "$LOG")" -eq 2 ] || fail "expected one record per handoff"
grep -Fq 'test \"quoted\"' "$LOG" || fail "escaped reason"
pass "explicit upstream requests require a reason and log exactly once"

set +e
HOME="$TMP/bad.glb" BLOOD_ALLOW_UPSTREAM=1 BLOOD_FALLBACK_REASON='unwritable log check' "$BIN" -P script.py -- --allow-upstream >"$TMP/out" 2>"$TMP/err"
RC_FB=$?
set -e
[ "$RC_FB" -eq 42 ] && grep -Fq -- '-P script.py -- --allow-upstream' "$TMP/out" || fail "logging blocked script"
grep -Fq 'could not append' "$TMP/err" || fail "missing log warning"
pass "unwritable state directory does not block opted-in Python fallback"

if "$BIN" inspect "$TMP/sphere.glb" --missing-flag >"$TMP/out" 2>"$TMP/err"; then fail "ignored flag"; fi
grep -Fq "$HINT" "$TMP/err" || fail "missing flag hint"
if "$BIN" convert "$TMP/sphere.glb" "$TMP/out.unknown" >"$TMP/out" 2>"$TMP/err"; then fail "unsupported format"; fi
grep -Fq "$HINT" "$TMP/err" || fail "missing format hint"
pass "unsupported native flags and formats prompt a PR on stderr"

set +e
BLOOD_USAGE_LOG="$TMP/custom.jsonl" BLOOD_ALLOW_UPSTREAM=1 BLOOD_FALLBACK_REASON='custom log test' "$BIN" --python-expr private_argument >"$TMP/out" 2>"$TMP/err"
RC_FB=$?
set -e
[ "$RC_FB" -eq 42 ] && grep -Fq 'falling back to upstream Blender' "$TMP/err" || fail "custom log handoff"
grep -Fq 'Python/bpy' "$TMP/custom.jsonl" || fail "missing custom fallback record"
if grep -q private_argument "$TMP/custom.jsonl"; then fail "argument leaked to usage log"; fi
[ "$(wc -l < "$LOG")" -eq 2 ] || fail "custom log also wrote to default"
pass "custom fallback log path, redacted arguments and exit code"

cat >"$TMP/parts.obj" <<'EOF'
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 2
v 1 0 2
v 1 1 2
v 0 1 2
g first
usemtl blue
f 1 2 3 4
g second
usemtl green
f 5 6 7 8
EOF
echo '100 0 0 0 0 0 0 0' >"$TMP/weights"
"$BIN" decimate "$TMP/parts.obj" "$TMP/reduced.obj" --budgets 1,2 --weights "$TMP/weights" --silhouette 4 --view 1,0,0
[ "$(grep -c '^f ' "$TMP/reduced.obj")" -eq 3 ] || fail "submesh budgets"
[ "$(grep -c '^g ' "$TMP/reduced.obj")" -eq 2 ] || fail "lost groups"
[ "$(grep -c '^usemtl ' "$TMP/reduced.obj")" -eq 2 ] || fail "lost materials"
if "$BIN" decimate "$TMP/parts.obj" "$TMP/bad.obj" --budgets 2 2>/dev/null; then fail "budget count"; fi
if "$BIN" decimate "$TMP/sphere.glb" "$TMP/bad.obj" --weights "$TMP/weights" 2>/dev/null; then fail "weight count"; fi
pass "independent group budgets, weights and view direction"

cat >"$TMP/fold.obj" <<'EOF'
v 0 0 0
v 1 0 0
v 0 1 0
v 0.5 0.001 0
v 2 0 0
f 1 2 3
f 2 1 4
f 1 2 5
EOF
"$BIN" sweep "$TMP/fold.obj" --repair "$TMP/clean.obj" --views 1 >"$TMP/report"
for field in intersecting_pairs folded_slivers zero_area; do
    grep -q "\"$field\":1" "$TMP/report" || fail "expected one $field"
done
"$BIN" sweep "$TMP/clean.obj" --views 1 --strict >"$TMP/report"
grep -q '"triangles":1' "$TMP/report" || fail "sliver repair"
pass "fold and degeneracy counts, repair and recheck"

"$BIN" convert "$TMP/sphere.glb" "$TMP/inner.glb" --scale 0.5
set +e
"$BIN" sweep "$TMP/sphere.glb" "$TMP/sphere.glb" --against "$TMP/inner.glb" --against "$TMP/sphere.glb" --views 3 --strict >"$TMP/report"
RC_SWEEP=$?
set -e
[ "$RC_SWEEP" -eq 1 ] || fail "strict sweep exit status"
grep -q '"frame":0.*"passed":true.*"frame":1.*"passed":false' "$TMP/report" || fail "frame order or clearance gate"
[ "$(grep -o '"covered_pixels"' "$TMP/report" | wc -l)" -eq 6 ] || fail "view count"
if "$BIN" sweep "$TMP/sphere.glb" --unsupported 2>"$TMP/err"; then fail "unsupported sweep flag"; fi
grep -Fq "$HINT" "$TMP/err" || fail "sweep hint"
pass "moving obstacle clearance, strict failure and per-view output"

# 9. Native declarative authoring pipeline (`build` -> GLB, OBJ+MTL, .blend, pose)
cat > "$TMP/author_scene.json" << 'EOF'
{
  "name": "AuthoredDemo",
  "frame_start": 1,
  "frame_end": 12,
  "materials": [
    {
      "name": "ShellMat",
      "base_color": [0.85, 0.88, 0.94, 1.0],
      "metallic": 0.2,
      "roughness": 0.3,
      "coat_weight": 0.3,
      "coat_roughness": 0.18,
      "procedural_texture": {
        "kind": "checker",
        "width": 32,
        "height": 32,
        "color_a": [230, 235, 245, 255],
        "color_b": [35, 45, 65, 255],
        "scale": 8
      }
    },
    {
      "name": "EdgeTrim",
      "base_color": [0.65, 0.72, 0.85, 1.0],
      "metallic": 0.6,
      "roughness": 0.2
    }
  ],
  "bones": [
    { "name": "Root", "parent": -1, "translation": [0, 0, 0] },
    { "name": "Upper", "parent": 0, "translation": [0, 1.0, 0] }
  ],
  "objects": [
    {
      "name": "BevelPlate",
      "kind": "extrude",
      "profile": [[-0.4,-0.4],[0.4,-0.4],[0.4,0.4],[-0.4,0.4]],
      "axis": "z",
      "min_d": -0.05,
      "max_d": 0.1,
      "bevel_offset": 0.02,
      "bevel_segments": 2,
      "bevel_profile": 0.55,
      "material_idx": 0,
      "bevel_material": 1,
      "uv_project": "box",
      "weighted_normals": true,
      "crease_deg": 45,
      "parent_bone": "Upper"
    },
    {
      "name": "EmblemRelief",
      "kind": "relief",
      "contour": [[-0.2,-0.2],[0.2,-0.2],[0.2,0.2],[-0.2,0.2]],
      "axis": "y",
      "base_d": 0.1,
      "rim_height": 0.015,
      "cap_height": 0.025,
      "back_depth": 0.01,
      "inset": 0.02,
      "material_idx": 0,
      "rim_material": 1,
      "parent_bone": "Upper"
    }
  ]
}
EOF
cat > "$TMP/pose.json" << 'EOF'
{
  "poses": [
    { "target": "Upper", "rotation_euler_deg": [0, 90, 0] }
  ]
}
EOF

BEFORE_BUILD_LOGS=0
if [ -f "$HOME/.local/state/blood-usage.jsonl" ]; then
    BEFORE_BUILD_LOGS="$(wc -l < "$HOME/.local/state/blood-usage.jsonl")"
fi

"$BIN" build "$TMP/author_scene.json" "$TMP/authored.glb" --summary > "$TMP/build_glb.json"
grep -q '"packed_textures": 1' "$TMP/build_glb.json" || fail "missing packed texture in build GLB"
"$BIN" inspect "$TMP/authored.glb" | grep -q '"uv_count"' || true
"$BIN" inspect "$TMP/authored.glb" | grep -q '"format": "glb"' || fail "authored GLB inspect"

mkdir -p "$TMP/tex_out"
"$BIN" build "$TMP/author_scene.json" "$TMP/authored.obj" --pose "$TMP/pose.json" --write-textures "$TMP/tex_out" --summary > "$TMP/build_obj.json"
grep -q '"pose_evaluated": true' "$TMP/build_obj.json" || fail "pose evaluation flag missing"
[ -s "$TMP/authored.obj.mtl" ] || fail "companion MTL missing"
grep -q '^mtllib ' "$TMP/authored.obj" || fail "mtllib missing"
grep -q '^vn ' "$TMP/authored.obj" || fail "authored vn normals missing"
grep -q 'map_Kd ShellMat.png' "$TMP/authored.obj.mtl" || fail "map_Kd missing in MTL"
[ -s "$TMP/tex_out/ShellMat.png" ] || fail "extracted procedural PNG missing"

"$BIN" build "$TMP/author_scene.json" "$TMP/authored.blend" --summary > "$TMP/build_blend.json"
"$BIN" inspect "$TMP/authored.blend" > "$TMP/blend_inspect.json"
grep -q '"objects": \["BevelPlate", "EmblemRelief"\]' "$TMP/blend_inspect.json" || fail "blend inspect objects mismatch"
grep -q '"images": \["ShellMat.png"\]' "$TMP/blend_inspect.json" || fail "blend inspect packed image missing"
if "$BIN" build "$TMP/author_scene.json" "$TMP/bad.unknown" 2>"$TMP/err"; then fail "unsupported build format"; fi
grep -Fq "$HINT" "$TMP/err" || fail "build hint missing"
AFTER_BUILD_LOGS=0
if [ -f "$HOME/.local/state/blood-usage.jsonl" ]; then
    AFTER_BUILD_LOGS="$(wc -l < "$HOME/.local/state/blood-usage.jsonl")"
fi
[ "$AFTER_BUILD_LOGS" -eq "$BEFORE_BUILD_LOGS" ] || fail "unexpected fallback log during native build ($BEFORE_BUILD_LOGS -> $AFTER_BUILD_LOGS)"
pass "native build pipeline (GLB+PNG, OBJ+MTL+pose, .blend SDNA, zero fallback)"

# 10. blend-audit CLI validation & corrupt/missing rejection
"$BIN" --help | grep -q "blend-audit" || fail "--help missing blend-audit"
if "$BIN" blend-audit "$TMP/bad.blend" >/dev/null 2>&1; then fail "blend-audit accepted corrupt .blend"; fi
if "$BIN" blend-audit "$TMP/does_not_exist.blend" >/dev/null 2>&1; then fail "blend-audit accepted missing .blend"; fi
if "$BIN" blend-audit "$TMP/bad.blend" --blank-threshold 2.0 >/dev/null 2>&1; then fail "blend-audit accepted bad threshold"; fi
if "$BIN" blend-audit "$TMP/bad.blend" --unsupported 2>"$TMP/err"; then fail "unsupported blend-audit flag"; fi
grep -Fq "$HINT" "$TMP/err" || fail "blend-audit hint"
pass "blend-audit help, validation and corrupt/missing rejection"

mkdir -p "$TMP/shots"
"$BIN" shots "$TMP/sphere.glb" "$TMP/shots" --preset full --width 128 --height 128 --sheet "$TMP/shots_sheet.png"
for v in front back left right top bottom three detail_upper_front detail_upper_back detail_mid_front detail_lower; do
    [ -s "$TMP/shots/$v.png" ] || fail "missing shot $v.png"
done
"$BIN" inspect "$TMP/shots_sheet.png" | grep -q '"format": "png"' || fail "shots sheet png"
"$BIN" compare "$TMP/shots/front.png" "$TMP/shots/three.png" "$TMP/cmp.png" --title "TEST" --left "BEFORE" --right "AFTER"
"$BIN" inspect "$TMP/cmp.png" | grep -q '"width": 262' || fail "compare png width"
"$BIN" sheet "$TMP/grid.png" "$TMP/shots/front.png" "$TMP/shots/back.png" "$TMP/shots/top.png" "$TMP/shots/bottom.png" --cols 2 --title "SIX" --labels "FRONT,BACK,TOP,BOTTOM"
"$BIN" inspect "$TMP/grid.png" | grep -q '"format": "png"' || fail "sheet png"
if command -v ffmpeg >/dev/null 2>&1; then
    "$BIN" reel "$TMP/sphere.glb" "$TMP/reel.mp4" --frames 12 --fps 12 --width 160 --height 160 --fast-mobile
    [ -s "$TMP/reel.mp4" ] || fail "reel.mp4 empty"
fi
pass "multi-view shots, compare sheet, grid sheet and reel video"

# 11. Fallback & gap ledger (fallback-stats / gaps / --json / --clear / disabled)
LEDGER="$TMP/cache/blender-blood/fallbacks.jsonl"
export BLENDER_BLOOD_FALLBACK_LOG="$LEDGER"
"$BIN" fallback-stats --clear >/dev/null
"$BIN" fallback-stats --json | grep -q '"total":0' || fail "empty ledger json"

set +e
"$BIN" -b "$TMP/secret_scene.blend" -P "$TMP/secret_script.py" -- --secret-arg >/dev/null 2>&1
"$BIN" --factory-startup >/dev/null 2>&1
"$BIN" inspect "$TMP/sphere.glb" --unknown-flag-xyz >/dev/null 2>&1
BLOOD_ALLOW_UPSTREAM=1 BLOOD_FALLBACK_REASON="ledger smoke" "$BIN" --version >/dev/null 2>&1
set -e

[ -s "$LEDGER" ] || fail "ledger file was not created"
if grep -Eq 'secret_scene|secret_script|secret-arg' "$LEDGER"; then fail "sensitive arg leaked to fallback ledger"; fi
"$BIN" fallback-stats --json > "$TMP/ledger_stats.json"
grep -q '"total":4' "$TMP/ledger_stats.json" || fail "expected 4 ledger entries: $(cat "$TMP/ledger_stats.json")"
grep -q '"mode":"bpy-script"' "$TMP/ledger_stats.json" || fail "missing bpy-script mode"
grep -q '"mode":"unsupported"' "$TMP/ledger_stats.json" || fail "missing unsupported mode"
grep -q '"mode":"explicit-bypass"' "$TMP/ledger_stats.json" || fail "missing explicit-bypass mode"
"$BIN" gaps | grep -q "python-script-disabled" || fail "gaps alias table output"

BLENDER_BLOOD_FALLBACK_LOG=0 "$BIN" --factory-startup >/dev/null 2>&1 || true
"$BIN" fallback-stats --json | grep -q '"total":4' || fail "disabled ledger still wrote"
"$BIN" fallback-stats --clear --json | grep -q '"total":0' || fail "clear ledger json"
[ ! -f "$LEDGER" ] || fail "ledger file still exists after --clear"
pass "fallback-stats/gaps ledger (record, sanitize, json, alias, disable, clear)"

# 12. Native .blend -> .glb / .glb -> .blend / .gltf / axis+rotate+translate / merge
"$BIN" convert "$TMP/authored.blend" "$TMP/from_blend.glb"
"$BIN" inspect "$TMP/from_blend.glb" | grep -q '"format": "glb"' || fail "blend -> glb inspect"
"$BIN" convert "$TMP/sphere.glb" "$TMP/roundtrip.gltf"
grep -q 'data:application/octet-stream;base64,' "$TMP/roundtrip.gltf" || fail "gltf base64 uri missing"
"$BIN" inspect "$TMP/roundtrip.gltf" | grep -q '"format": "gltf"' || fail "gltf inspect"
"$BIN" convert "$TMP/sphere.glb" "$TMP/sphere_out.blend"
"$BIN" inspect "$TMP/sphere_out.blend" | grep -q '"format": "blend"' || fail "glb -> blend inspect"
"$BIN" convert "$TMP/sphere.glb" "$TMP/xformed.glb" --axis zup-to-yup --rotate 0,90,0 --translate 2,0,-1
"$BIN" inspect "$TMP/xformed.glb" | grep -q '"format": "glb"' || fail "xformed glb inspect"
"$BIN" demo "$TMP/box.glb" --shape box
"$BIN" merge "$TMP/merged.glb" "$TMP/box.glb" "$TMP/sphere.glb" --ground --recompute-normals
MERGED_TRIS="$("$BIN" inspect "$TMP/merged.glb" | grep '"triangles"' | sed 's/[^0-9]//g')"
BOX_TRIS="$("$BIN" inspect "$TMP/box.glb" | grep '"triangles"' | sed 's/[^0-9]//g')"
SPH_TRIS="$("$BIN" inspect "$TMP/sphere.glb" | grep '"triangles"' | sed 's/[^0-9]//g')"
[ "$MERGED_TRIS" -eq "$((BOX_TRIS + SPH_TRIS))" ] || fail "merged tris mismatch: $MERGED_TRIS != $BOX_TRIS + $SPH_TRIS"
pass "native .blend<->.glb, .gltf, axis/rotate/translate, and merge"

# 13. Procedural modifier stack CLI (`modify` across GLB/OBJ/STL/PLY/.blend) + declarative `build` modifiers
"$BIN" modify "$TMP/box.glb" "$TMP/box_bev.glb" --bevel 0.1,35
BEV_TRIS="$("$BIN" inspect "$TMP/box_bev.glb" | grep '"triangles"' | sed 's/[^0-9]//g')"
[ "$BEV_TRIS" -eq 44 ] || fail "bevel tris mismatch: $BEV_TRIS != 44"
"$BIN" modify "$TMP/box.glb" "$TMP/box_sub.obj" --subdivide 1
SUB_TRIS="$("$BIN" inspect "$TMP/box_sub.obj" | grep '"triangles"' | sed 's/[^0-9]//g')"
[ "$SUB_TRIS" -eq 48 ] || fail "subdivide tris mismatch: $SUB_TRIS != 48"
"$BIN" modify "$TMP/box.glb" "$TMP/box_arr.blend" --array 3,2.0,0,0 --mirror x
"$BIN" inspect "$TMP/box_arr.blend" | grep -q '"format": "blend"' || fail "modify -> .blend inspect"
"$BIN" modify "$TMP/box.glb" "$TMP/box_rad.stl" --array-radial 4,y,90
RAD_TRIS="$("$BIN" inspect "$TMP/box_rad.stl" | grep '"triangles"' | sed 's/[^0-9]//g')"
[ "$RAD_TRIS" -eq 48 ] || fail "array-radial tris mismatch: $RAD_TRIS != 48"
"$BIN" modify "$TMP/box.glb" "$TMP/box_sol.ply" --solidify 0.2
SOL_TRIS="$("$BIN" inspect "$TMP/box_sol.ply" | grep '"triangles"' | sed 's/[^0-9]//g')"
[ "$SOL_TRIS" -eq 24 ] || fail "solidify tris mismatch: $SOL_TRIS != 24"
cat > "$TMP/mod_scene.json" << 'EOF'
{
  "name": "ModBuild",
  "objects": [
    {
      "name": "ModBox",
      "kind": "box",
      "size": [1.0, 1.0, 1.0],
      "modifiers": [
        { "type": "bevel", "width": 0.1, "angle_deg": 35.0 },
        { "type": "array_linear", "count": 2, "dx": 2.0, "dy": 0.0, "dz": 0.0 }
      ]
    }
  ]
}
EOF
"$BIN" build "$TMP/mod_scene.json" "$TMP/mod_built.glb" --summary | grep -q '"triangles": 88' || fail "author declarative modifiers tri count"
pass "modify CLI (bevel/subdivide/array/mirror/radial/solidify) & author modifiers JSON"

# 14. Pure-Blood baseline JPEG decode & JPEG-textured GLB render + reel --fast-mobile skips redundant mobile-video
if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -loglevel error -y -f lavfi -i "color=c=0xe83820:s=16x16" -frames:v 1 -pix_fmt yuvj420p -q:v 2 "$TMP/tex.jpg"
    "$BIN" inspect "$TMP/tex.jpg" | grep -q '"format": "jpeg"' || fail "jpeg inspect format"
    cat > "$TMP/jpg_scene.json" << 'EOF'
{
  "name": "JpgScene",
  "materials": [
    {
      "name": "JpgMat",
      "base_color": [1.0, 1.0, 1.0, 1.0],
      "metallic": 0.0,
      "roughness": 0.6,
      "texture_path": "tex.jpg"
    }
  ],
  "objects": [
    {
      "name": "TexturedBox",
      "kind": "box",
      "size": [1.5, 1.5, 1.5],
      "material_idx": 0,
      "uv_project": "box"
    }
  ]
}
EOF
    "$BIN" build "$TMP/jpg_scene.json" "$TMP/jpg_box.glb" --summary | grep -q '"packed_textures": 1' || fail "jpg build GLB packed texture"
    "$BIN" render "$TMP/jpg_box.glb" "$TMP/jpg_render.png" --width 128 --height 128 --angle 35 --elevation 20
    [ -s "$TMP/jpg_render.png" ] || fail "jpg_render.png empty"
    "$BIN" inspect "$TMP/jpg_render.png" | grep -q '"format": "png"' || fail "jpg_render.png valid PNG"
    "$BIN" build "$TMP/jpg_scene.json" "$TMP/jpg_box.blend" --summary | grep -q '"packed_textures": 1' || fail "jpg build .blend packed texture"
    "$BIN" render "$TMP/jpg_box.blend" "$TMP/jpg_blend_render.png" --width 128 --height 128 --angle 35 --elevation 20
    [ -s "$TMP/jpg_blend_render.png" ] || fail "jpg_blend_render.png empty"

    # Verify --fast-mobile + --mobile at <=540p30 does NOT invoke redundant mobile-video
    mkdir -p "$TMP/fakebin"
    cat > "$TMP/fakebin/mobile-video" << EOF
#!/usr/bin/env bash
touch "$TMP/mobile_video_called"
exit 0
EOF
    chmod +x "$TMP/fakebin/mobile-video"
    PATH="$TMP/fakebin:$PATH" "$BIN" reel "$TMP/box.glb" "$TMP/reel_fm.mp4" --frames 8 --fps 24 --width 160 --height 160 --fast-mobile --mobile
    [ -s "$TMP/reel_fm.mp4" ] || fail "reel_fm.mp4 empty"
    [ ! -f "$TMP/mobile_video_called" ] || fail "mobile-video was called redundantly under --fast-mobile"
    pass "JPEG inspect/GLB/.blend render & reel --fast-mobile skips redundant mobile-video"
fi

# 15. Declarative keyframe animations, glTF 2.0 animations[] export, inspect, and --anim/--frame posed build/render/shots
cat > "$TMP/anim_scene.json" << 'EOF'
{
  "name": "AnimRigDemo",
  "bones": [
    { "name": "Root", "parent": -1, "translation": [0, 0, 0] },
    { "name": "Upper", "parent": 0, "translation": [0, 1.0, 0] }
  ],
  "materials": [
    { "name": "ArmMat", "base_color": [0.85, 0.35, 0.25, 1.0], "metallic": 0.1, "roughness": 0.4 }
  ],
  "objects": [
    {
      "name": "ArmBar",
      "kind": "box",
      "size": [0.4, 2.0, 0.4],
      "material_idx": 0,
      "joints": [
        [1,0,0,0], [1,0,0,0], [1,0,0,0], [1,0,0,0],
        [1,0,0,0], [1,0,0,0], [1,0,0,0], [1,0,0,0]
      ],
      "weights": [
        [1,0,0,0], [1,0,0,0], [1,0,0,0], [1,0,0,0],
        [1,0,0,0], [1,0,0,0], [1,0,0,0], [1,0,0,0]
      ]
    }
  ],
  "animations": [
    {
      "name": "Wave",
      "fps": 30,
      "channels": [
        {
          "bone": "Upper",
          "pos_keys": [[0, 0.0, 1.0, 0.0], [15, 0.5, 1.2, 0.0], [30, 0.0, 1.0, 0.0]],
          "rot_keys": [[0, 0, 0, 0], [15, 0, 0, 90], [30, 0, 0, 0]],
          "scale_keys": [[0, 1, 1, 1], [15, 1.0, 1.0, 1.0], [30, 1, 1, 1]]
        }
      ]
    }
  ]
}
EOF
"$BIN" build "$TMP/anim_scene.json" "$TMP/anim.glb" --summary > "$TMP/anim_build.json"
grep -q '"animations": 1' "$TMP/anim_build.json" || fail "animated GLB build summary missing animations: 1"
"$BIN" inspect "$TMP/anim.glb" > "$TMP/anim_inspect.json"
grep -q '"animations": 1' "$TMP/anim_inspect.json" || fail "inspect anim.glb missing animations: 1"
grep -q '"animation_names": \["Wave"\]' "$TMP/anim_inspect.json" || fail "inspect anim.glb missing animation_names Wave"

"$BIN" build "$TMP/anim_scene.json" "$TMP/anim_f0.glb" --anim Wave --frame 0 --summary > "$TMP/anim_f0_build.json"
"$BIN" build "$TMP/anim_scene.json" "$TMP/anim_f15.glb" --anim Wave --frame 15 --summary > "$TMP/anim_f15_build.json"
grep -q '"pose_evaluated": true' "$TMP/anim_f15_build.json" || fail "anim_f15 build did not evaluate pose"
grep -q '"animations": 0' "$TMP/anim_f15_build.json" || fail "baked anim_f15.glb should not carry duplicate animations"
BBOX_F0="$("$BIN" inspect "$TMP/anim_f0.glb" | grep '"bbox_max"')"
BBOX_F15="$("$BIN" inspect "$TMP/anim_f15.glb" | grep '"bbox_max"')"
[ "$BBOX_F0" != "$BBOX_F15" ] || fail "baked frame 0 and frame 15 bbox_max matched unexpectedly: $BBOX_F0"
"$BIN" build "$TMP/anim_scene.json" "$TMP/anim_f15.obj" --anim Wave --frame 15 --summary | grep -q '"pose_evaluated": true' || fail "OBJ baked frame 15 pose_evaluated"

"$BIN" render "$TMP/anim.glb" "$TMP/anim_r0.png" --anim Wave --frame 0 --width 128 --height 128 --angle 0 --elevation 10
"$BIN" render "$TMP/anim.glb" "$TMP/anim_r15.png" --anim Wave --frame 15 --width 128 --height 128 --angle 0 --elevation 10
"$BIN" inspect "$TMP/anim_r0.png" | grep -q '"format": "png"' || fail "anim_r0.png invalid"
"$BIN" inspect "$TMP/anim_r15.png" | grep -q '"format": "png"' || fail "anim_r15.png invalid"
if cmp -s "$TMP/anim_r0.png" "$TMP/anim_r15.png"; then fail "rendered frame 0 and frame 15 PNGs are identical"; fi

"$BIN" render "$TMP/anim_scene.json" "$TMP/anim_json_r15.png" --anim Wave --frame 15 --width 128 --height 128 --angle 0 --elevation 10
"$BIN" inspect "$TMP/anim_json_r15.png" | grep -q '"format": "png"' || fail "anim_json_r15.png invalid"

mkdir -p "$TMP/anim_shots"
"$BIN" shots "$TMP/anim.glb" "$TMP/anim_shots" --preset six --anim Wave --frame 15 --width 96 --height 96
for v in front back left right top bottom; do
    [ -s "$TMP/anim_shots/$v.png" ] || fail "missing anim shot $v.png"
done

if "$BIN" build "$TMP/anim_scene.json" "$TMP/bad_anim.glb" --anim NoSuchClip --frame 5 >/dev/null 2>&1; then fail "build accepted nonexistent anim"; fi
if "$BIN" render "$TMP/anim.glb" "$TMP/bad_anim.png" --anim NoSuchClip --frame 5 >/dev/null 2>&1; then fail "render accepted nonexistent anim"; fi
pass "keyframe animation export (glTF 2.0 animations[]), inspect, and --anim/--frame posed build/render/shots"

# 16. Multi-threaded backend probe (gpu-info, info threads/gpu) & deterministic mt-render
"$BIN" info | grep -q "threads=" || fail "info missing threads="
"$BIN" info | grep -q "gpu=" || fail "info missing gpu="
"$BIN" gpu-info --json | grep -q '"cpu_threads":' || fail "gpu-info --json missing cpu_threads"
"$BIN" gpu-info --json | grep -q '"metal":' || fail "gpu-info --json missing metal"
"$BIN" gpu-info --json | grep -q '"hwrt_enabled":' || fail "gpu-info --json missing hwrt_enabled"
"$BIN" gpu-info --json | grep -q '"cuda":' || fail "gpu-info --json missing cuda"
"$BIN" gpu-info --json | grep -q '"vulkan":' || fail "gpu-info --json missing vulkan"
"$BIN" mt-render "$TMP/sphere.glb" "$TMP/mt1.png" --width 96 --height 96 --samples 4 --bounces 3 --threads 1 --gpu cpu --timing | grep -q '"backend":"cpu"'
"$BIN" mt-render "$TMP/sphere.glb" "$TMP/mt4.png" --width 96 --height 96 --samples 4 --bounces 3 --threads 4 --gpu cpu --timing | grep -q '"threads":4'
cmp -s "$TMP/mt1.png" "$TMP/mt4.png" || fail "mt-render 1-thread and 4-thread outputs differ"
head -c 8 "$TMP/mt4.png" | xxd -p | grep -qi "89504e470d0a1a0a" || fail "mt4.png invalid PNG magic"
if "$BIN" mt-render "$TMP/sphere.glb" "$TMP/mt_bad.png" --gpu invalid >/dev/null 2>&1; then fail "mt-render accepted invalid --gpu"; fi
pass "gpu-info + info backend fields + deterministic multi-threaded mt-render (1 vs 4 threads)"

# 17. Native studio card pipeline: IBL presets, atmospheric backdrop, reflective floor, transparent cutout & batch multi-size export
"$BIN" card "$TMP/sphere.glb" "$TMP/card_single.png" --preset dramatic --width 320 --height 400 > "$TMP/card_single.json"
[ -s "$TMP/card_single.png" ] || fail "card single PNG empty"
grep -q '"preset":"dramatic"' "$TMP/card_single.json" || fail "card manifest missing dramatic preset"
grep -q '"ibl":"procedural:dramatic"' "$TMP/card_single.json" || fail "card manifest missing procedural IBL"
file "$TMP/card_single.png" | grep -q "320 x 400" || fail "card single PNG wrong dimensions"

mkdir -p "$TMP/card_batch"
"$BIN" card "$TMP/sphere.glb" "$TMP/card_batch" --preset cyber --sizes hero,shop,square,icon --floor-reflect 0.6 > "$TMP/card_batch.json"
file "$TMP/card_batch/sphere-hero.png" | grep -q "1600 x 2000" || fail "card batch hero dims"
file "$TMP/card_batch/sphere-shop.png" | grep -q "1024 x 1280" || fail "card batch shop dims"
file "$TMP/card_batch/sphere-square.png" | grep -q "1024 x 1024" || fail "card batch square dims"
file "$TMP/card_batch/sphere-icon.png" | grep -q "512 x 512" || fail "card batch icon dims"
grep -q '"name":"hero"' "$TMP/card_batch.json" || fail "card batch manifest missing hero"
pass "studio card single & multi-size batch export (hero 1600x2000, shop, square, icon)"

"$BIN" card "$TMP/sphere.glb" "$TMP/card_trans.png" --preset studio --transparent --no-floor --width 192 --height 240 > "$TMP/card_trans.json"
grep -q '"transparent":true' "$TMP/card_trans.json" || fail "card transparent flag missing"
file "$TMP/card_trans.png" | grep -q "192 x 240" || fail "card trans dims"
"$BIN" render "$TMP/sphere.glb" "$TMP/render_studio.png" --preset warm --width 192 --height 240
file "$TMP/render_studio.png" | grep -q "192 x 240" || fail "render --preset warm dims"
if "$BIN" card "$TMP/sphere.glb" "$TMP/card_bad_hdr.png" --hdr "$TMP/missing.hdr" --width 64 --height 64 >/dev/null 2>&1; then fail "card accepted missing .hdr"; fi

# Round-trip procedural studio dome export (--save-hdr) -> reload (--hdr)
"$BIN" card "$TMP/sphere.glb" "$TMP/card_hdr.png" --preset studio --save-hdr "$TMP/proc_studio.hdr" --width 160 --height 200 > "$TMP/card_hdr.json"
[ -s "$TMP/proc_studio.hdr" ] || fail "save-hdr output empty"
"$BIN" card "$TMP/sphere.glb" "$TMP/card_hdr2.png" --hdr "$TMP/proc_studio.hdr" --width 160 --height 200 > "$TMP/card_hdr2.json"
grep -q '"ibl":' "$TMP/card_hdr2.json" || fail "card hdr manifest missing ibl"
file "$TMP/card_hdr2.png" | grep -q "160 x 200" || fail "card hdr2 dims"
pass "studio card transparent cutout, render --preset, --save-hdr, and custom Radiance .hdr IBL"

# 18. Native multi-bounce BVH path tracer (standalone + --engine pathtrace on render/shots)
"$BIN" pathtrace "$TMP/sphere.glb" "$TMP/pt_sphere.png" --width 128 --height 128 --samples 8 --bounces 3 --preset studio
[ -s "$TMP/pt_sphere.png" ] || fail "pathtrace output empty"
head -c 8 "$TMP/pt_sphere.png" | xxd -p | grep -qi "89504e470d0a1a0a" || fail "pt_sphere.png invalid PNG magic"
"$BIN" inspect "$TMP/pt_sphere.png" | grep -q '"format": "png"' || fail "pt_sphere.png inspect failed"

"$BIN" pathtrace "$TMP/sphere.glb" "$TMP/pt_cutout.png" --width 96 --height 96 --samples 4 --bounces 2 --transparent --no-floor --no-denoise
[ -s "$TMP/pt_cutout.png" ] || fail "pathtrace transparent output empty"
"$BIN" inspect "$TMP/pt_cutout.png" | grep -q '"format": "png"' || fail "pt_cutout.png inspect failed"

"$BIN" render "$TMP/sphere.glb" "$TMP/render_pt.png" --engine pathtrace --width 96 --height 96 --samples 6 --bounces 2 --preset dramatic --threads 0 --gpu auto
[ -s "$TMP/render_pt.png" ] || fail "render --engine pathtrace output empty"
"$BIN" inspect "$TMP/render_pt.png" | grep -q '"format": "png"' || fail "render_pt.png inspect failed"

mkdir -p "$TMP/pt_shots"
"$BIN" shots "$TMP/sphere.glb" "$TMP/pt_shots" --preset six --engine pathtrace --width 64 --height 64 --samples 4 --bounces 2
for v in front back left right top bottom; do
    [ -s "$TMP/pt_shots/$v.png" ] || fail "missing pathtrace shot $v.png"
done
pass "pathtrace subcommand + --engine pathtrace on render and shots"

# 19. Pure-Blood multi-shot film engine (`film-demo` -> single PNG, frames dir, streaming MP4, mt & pathtrace)
"$BIN" film-demo "$TMP/demo_film.json" --width 160 --height 120 --fps 12 --frames 12 --samples 2
[ -s "$TMP/demo_film.json" ] || fail "film-demo json empty"

# Single-still look-dev (--shot 01 --frame 0 -> PNG)
"$BIN" film "$TMP/demo_film.json" "$TMP/film_still.png" --engine raster --shot 01 --frame 0
[ -s "$TMP/film_still.png" ] || fail "film still PNG empty"
"$BIN" inspect "$TMP/film_still.png" | grep -q '"format": "png"' || fail "film_still.png invalid PNG"

# Multi-threaded / GPU BVH path-trace still (--engine mt)
"$BIN" film "$TMP/demo_film.json" "$TMP/film_mt.png" --engine mt --gpu cpu --threads 2 --shot 01 --frame 0 --width 96 --height 72 --samples 2 --bounces 2
[ -s "$TMP/film_mt.png" ] || fail "film mt PNG empty"
"$BIN" inspect "$TMP/film_mt.png" | grep -q '"format": "png"' || fail "film_mt.png invalid PNG"

# Multi-frame film with SVGF enabled (default for mt multi-frame), disabled via --no-svgf / BLENDER_BLOOD_SVGF=0, and SW BVH override
"$BIN" film "$TMP/demo_film.json" "$TMP/film_svgf_frames" --engine mt --gpu auto --width 96 --height 72 --samples 2 --bounces 2 --svgf > "$TMP/film_svgf_report.json"
grep -q '"svgf":true' "$TMP/film_svgf_report.json" || fail "film --svgf report missing svgf:true: $(cat "$TMP/film_svgf_report.json")"
grep -q '"hwrt":' "$TMP/film_svgf_report.json" || fail "film --svgf report missing hwrt: $(cat "$TMP/film_svgf_report.json")"
[ -s "$TMP/film_svgf_frames/frame_0000.png" ] || fail "film svgf frames missing frame_0000.png"
[ -s "$TMP/film_svgf_frames/frame_0011.png" ] || fail "film svgf frames missing frame_0011.png"
BLENDER_BLOOD_HWRT=0 "$BIN" film "$TMP/demo_film.json" "$TMP/film_sw_frames" --engine mt --gpu auto --width 64 --height 48 --samples 1 --bounces 2 --start-frame 0 --end-frame 3 > "$TMP/film_sw_report.json"
grep -q '"hwrt":false' "$TMP/film_sw_report.json" || fail "BLENDER_BLOOD_HWRT=0 report expected hwrt:false: $(cat "$TMP/film_sw_report.json")"
grep -q '"svgf":true' "$TMP/film_sw_report.json" || fail "film multi-frame mt default expected svgf:true: $(cat "$TMP/film_sw_report.json")"
BLENDER_BLOOD_SVGF=0 "$BIN" film "$TMP/demo_film.json" "$TMP/film_nosvgf.png" --engine mt --gpu auto --shot 01 --frame 0 --width 64 --height 48 --samples 1 --bounces 2 --svgf > "$TMP/film_nosvgf_report.json"
grep -q '"svgf":false' "$TMP/film_nosvgf_report.json" || fail "BLENDER_BLOOD_SVGF=0 report expected svgf:false: $(cat "$TMP/film_nosvgf_report.json")"
"$BIN" film "$TMP/demo_film.json" "$TMP/film_nosvgf2.png" --engine mt --gpu auto --shot 01 --frame 0 --width 64 --height 48 --samples 1 --bounces 2 --no-svgf > "$TMP/film_nosvgf2_report.json"
grep -q '"svgf":false' "$TMP/film_nosvgf2_report.json" || fail "film --no-svgf report expected svgf:false: $(cat "$TMP/film_nosvgf2_report.json")"
"$BIN" pathtrace "$TMP/sphere.glb" "$TMP/pt_svgf.png" --width 64 --height 64 --samples 2 --bounces 2 --svgf
[ -s "$TMP/pt_svgf.png" ] || fail "pathtrace --svgf output empty"

# Frame directory dump
"$BIN" film "$TMP/demo_film.json" "$TMP/film_frames" --engine raster --shot 02 --width 96 --height 72 --quiet
[ -s "$TMP/film_frames/frame_0000.png" ] || fail "film frames dir missing frame_0000.png"
"$BIN" inspect "$TMP/film_frames/frame_0000.png" | grep -q '"format": "png"' || fail "film frame_0000.png invalid"

# Direct raw-RGBA streaming into ffmpeg -> MP4 (+ optional audio + ffprobe verification)
if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -loglevel error -y -f lavfi -i "sine=frequency=440:duration=1.2" "$TMP/film_audio.wav"
    "$BIN" film "$TMP/demo_film.json" "$TMP/film_out.mp4" --engine raster --audio "$TMP/film_audio.wav" --fast-mobile > "$TMP/film_report.json"
    [ -s "$TMP/film_out.mp4" ] || fail "film_out.mp4 empty"
    grep -q '"frames":12' "$TMP/film_report.json" || fail "film report frames mismatch: $(cat "$TMP/film_report.json")"
    if command -v ffprobe >/dev/null 2>&1; then
        ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of default=nw=1 "$TMP/film_out.mp4" > "$TMP/film_probe.txt"
        grep -q "width=160" "$TMP/film_probe.txt" || fail "ffprobe width mismatch: $(cat "$TMP/film_probe.txt")"
        grep -q "height=120" "$TMP/film_probe.txt" || fail "ffprobe height mismatch: $(cat "$TMP/film_probe.txt")"
        ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of default=nw=1 "$TMP/film_out.mp4" | grep -q "codec_name=aac" || fail "ffprobe missing aac audio stream"
    fi
fi

# Explicit film CRF must survive encoder selection. Check the bitstream, not just the codec name.
for invalid in 52 -1 abc; do
    if "$BIN" film "$TMP/demo_film.json" "$TMP/invalid.mp4" --crf "$invalid" 2>"$TMP/crf_error"; then
        fail "film accepted invalid --crf $invalid"
    fi
    grep -q -- '--crf requires' "$TMP/crf_error" || fail "unexpected invalid CRF error"
done
if "$BIN" film "$TMP/demo_film.json" "$TMP/invalid.mp4" --crf 15 --fast-mobile 2>"$TMP/crf_error"; then
    fail "film accepted both explicit CRF and a fixed bitrate"
fi
grep -q -- 'cannot be combined' "$TMP/crf_error" || fail "unexpected CRF conflict error"
if command -v ffmpeg >/dev/null 2>&1; then
    "$BIN" film "$TMP/demo_film.json" "$TMP/film_crf.mp4" --engine raster --crf 15 --quiet
    LC_ALL=C grep -aFq 'crf=15.0' "$TMP/film_crf.mp4" || fail "film lost explicit x264 CRF"
fi
pass "film explicit CRF and invalid rate control"

# Static-geometry camera-pan BVH reuse check
cat > "$TMP/static_cam.json" << 'EOF'
{
  "name": "StaticCamReuse",
  "fps": 24,
  "width": 96,
  "height": 72,
  "samples": 2,
  "bounces": 2,
  "assets": [
    { "name": "orb", "kind": "sphere", "radius": 0.8, "color": [0.9, 0.35, 0.25, 1.0], "metallic": 0.3, "roughness": 0.25 }
  ],
  "instances": [
    { "name": "hero", "asset": "orb", "pos": [0, 0.8, 0] }
  ],
  "lights": [
    { "name": "key", "type": "area", "pos": [2.5, 3.0, 2.5], "target": [0, 0.8, 0], "color": [1, 0.95, 0.9], "intensity": 8.0, "width": 2.0, "height": 2.0 }
  ],
  "shots": [
    {
      "id": "01",
      "start_frame": 0,
      "end_frame": 6,
      "camera": {
        "eye_keys": [[0, -2.5, 1.4, 3.5, "ease"], [6, 2.5, 1.4, 3.5, "ease"]],
        "target": [0, 0.8, 0],
        "fov_deg": 38
      }
    }
  ]
}
EOF
"$BIN" film "$TMP/static_cam.json" "$TMP/static_frames" --engine mt --threads 2 > "$TMP/static_report.json"
grep -q '"bvh_builds":1' "$TMP/static_report.json" || fail "expected bvh_builds:1 on static camera pan: $(cat "$TMP/static_report.json")"
grep -q '"bvh_reuses":5' "$TMP/static_report.json" || fail "expected bvh_reuses:5 on static camera pan: $(cat "$TMP/static_report.json")"

# Negative checks
if "$BIN" film "$TMP/demo_film.json" "$TMP/bad_shot.png" --shot nonexistent --frame 0 >/dev/null 2>&1; then fail "film accepted bad --shot"; fi
if "$BIN" film "$TMP/demo_film.json" "$TMP/bad_eng.png" --engine invalid >/dev/null 2>&1; then fail "film accepted bad --engine"; fi
pass "film-demo + multi-shot film engine (still PNG, mt, frames dir, streaming MP4+audio, ffprobe)"

# 20. Production film upgrades: exclude_objects, hierarchical object_tracks, per-shot matte, PNG overlays alpha fade
cat > "$TMP/rig_scene.json" << 'EOF'
{
  "name": "SegmentedRig",
  "materials": [
    { "name": "BodyMat", "base_color": [0.9, 0.25, 0.2, 1.0], "metallic": 0.2, "roughness": 0.35 },
    { "name": "HeadMat", "base_color": [0.2, 0.75, 0.95, 1.0], "metallic": 0.3, "roughness": 0.25 },
    { "name": "BackdropMat", "base_color": [0.05, 0.95, 0.1, 1.0], "metallic": 0.0, "roughness": 0.9 }
  ],
  "objects": [
    { "name": "LowerTorso", "kind": "box", "size": [0.8, 0.9, 0.5], "translation": [0, 0.45, 0], "material_idx": 0 },
    { "name": "UpperTorso", "kind": "box", "size": [0.7, 0.8, 0.45], "translation": [0, 1.3, 0], "material_idx": 1 },
    { "name": "Cyc", "kind": "box", "size": [10.0, 10.0, 0.2], "translation": [0, 1.5, -1.5], "material_idx": 2 }
  ]
}
EOF
"$BIN" build "$TMP/rig_scene.json" "$TMP/seg_rig.blend" >/dev/null
[ -s "$TMP/seg_rig.blend" ] || fail "seg_rig.blend empty"

if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -loglevel error -y -f lavfi -i "color=c=0xffcc00@0.9:s=96x24:d=0.1,format=rgba" -frames:v 1 "$TMP/ov_caption.png"
    cat > "$TMP/rig_film.json" << EOF
{
  "name": "RigOverlaysFilm",
  "fps": 12,
  "width": 120,
  "height": 120,
  "samples": 2,
  "bounces": 2,
  "enable_floor": false,
  "matte": { "top_px": 20, "bottom_px": 20, "color": [0.03, 0.03, 0.03] },
  "overlays": [
    {
      "path": "$TMP/ov_caption.png",
      "start_frame": 0,
      "end_frame": 4,
      "alpha": [{"frame": 0, "value": 0.0}, {"frame": 2, "value": 1.0, "interp": "ease"}],
      "x": 12,
      "y": [{"frame": 0, "value": 12}, {"frame": 2, "value": 4, "interp": "ease"}]
    }
  ],
  "assets": [
    { "name": "rig", "path": "$TMP/seg_rig.blend", "exclude_objects": ["Cyc"] }
  ],
  "instances": [
    {
      "name": "hero",
      "asset": "rig",
      "object_tracks": [
        { "object": "LowerTorso", "pivot": [0, 0, 0], "rot_deg": [[0, 0, 0, 0], [3, 0, 0, 35]] },
        { "object": "UpperTorso", "parent": "LowerTorso", "rot_deg": [[0, 0, 0, 0], [3, 0, 25, 20]] }
      ]
    }
  ],
  "lights": [
    { "name": "spot_key", "type": "spot", "pos": [2.0, 3.0, 3.5], "target": [0, 0.9, 0], "color": [1, 0.95, 0.9], "intensity": 8.0, "spot_angle_deg": 32.0, "spot_softness": 0.4 }
  ],
  "shots": [
    {
      "id": "act1",
      "start_frame": 0,
      "end_frame": 3,
      "camera": { "eye": [0, 1.0, 4.2], "target": [0, 0.9, 0], "fov_deg": 42, "aperture": 0.05, "focus_dist": 0.0 },
      "post_fx": { "bloom_strength": 0.25, "bloom_threshold": 0.65 }
    },
    {
      "id": "act2",
      "start_frame": 3,
      "end_frame": 5,
      "matte": { "top_px": 0, "bottom_px": 0 },
      "camera": { "eye": [0, 1.0, 4.2], "target": [0, 0.9, 0], "fov_deg": 42 }
    }
  ]
}
EOF
    "$BIN" film "$TMP/rig_film.json" "$TMP/rig_frames" --engine raster --quiet
    for f in frame_0000.png frame_0001.png frame_0002.png frame_0003.png frame_0004.png; do
        [ -s "$TMP/rig_frames/$f" ] || fail "missing $f from rig_film"
        "$BIN" inspect "$TMP/rig_frames/$f" | grep -q '"format": "png"' || fail "$f invalid PNG"
    done
    # Frame 0 has overlay alpha 0 + matte; frame 2 has overlay alpha 1 + rotated rig -> must differ
    cmp -s "$TMP/rig_frames/frame_0000.png" "$TMP/rig_frames/frame_0002.png" && fail "frame_0000 and frame_0002 unexpectedly identical"
    # Frame 0 has matte top_px=20; frame 3 switches to full-bleed (matte disabled) -> must differ
    cmp -s "$TMP/rig_frames/frame_0000.png" "$TMP/rig_frames/frame_0003.png" && fail "act1 matte and act2 full-bleed unexpectedly identical"
    # Exact pixel check on frame_0002 top matte bar with yellow overlay (x=20,y=8) vs matte pixel (x=2,y=2)
    ffmpeg -loglevel error -y -i "$TMP/rig_frames/frame_0002.png" -f rawvideo -pix_fmt rgba "$TMP/f2.raw"
    ffmpeg -loglevel error -y -i "$TMP/rig_frames/frame_0003.png" -f rawvideo -pix_fmt rgba "$TMP/f3.raw"
    # Read RGB at (x=2,y=2) of frame_0002 (matte bar ~8,8,8) and (x=20,y=8) of frame_0002 (yellow overlay ~230+)
    OV_R="$(od -An -tu1 -j $(( (8 * 120 + 20) * 4 )) -N 1 "$TMP/f2.raw" | tr -d ' ')"
    MT_R="$(od -An -tu1 -j $(( (2 * 120 + 2) * 4 )) -N 1 "$TMP/f2.raw" | tr -d ' ')"
    [ "$OV_R" -gt 180 ] || fail "expected yellow overlay pixel R>180 at (20,8) on frame_0002, got $OV_R"
    [ "$MT_R" -lt 20 ] || fail "expected dark matte pixel R<20 at (2,2) on frame_0002, got $MT_R"
    # Ensure act2 (frame_0003) matte is off: top-left pixel differs from dark matte [8,8,8]
    A2_B="$(od -An -tu1 -j $(( (2 * 120 + 2) * 4 + 2 )) -N 1 "$TMP/f3.raw" | tr -d ' ')"
    [ "$A2_B" -gt 12 ] || fail "expected act2 full-bleed background B>12 at (2,2), got $A2_B"
    pass "film exclude_objects, hierarchical object_tracks, per-shot matte, and PNG overlays alpha fade"
fi

# 21. Film --start-frame, --end-frame, --resume (frame_NNNNNN.png + skipped_frames), and --fast-png
"$BIN" film "$TMP/demo_film.json" "$TMP/slice_frames" --engine raster --width 96 --height 72 --start-frame 2 --end-frame 5 > "$TMP/slice1.json"
grep -q '"frames":3' "$TMP/slice1.json" || fail "film slice1 frames mismatch: $(cat "$TMP/slice1.json")"
grep -q '"skipped_frames":0' "$TMP/slice1.json" || fail "film slice1 skipped_frames mismatch: $(cat "$TMP/slice1.json")"
for f in frame_000002.png frame_000003.png frame_000004.png; do
    [ -s "$TMP/slice_frames/$f" ] || fail "missing slice frame $f"
done
[ ! -e "$TMP/slice_frames/frame_000001.png" ] || fail "unexpected frame_000001.png"
[ ! -e "$TMP/slice_frames/frame_000005.png" ] || fail "unexpected frame_000005.png"
"$BIN" inspect "$TMP/slice_frames/frame_000002.png" | grep -q '"format": "png"' || fail "slice frame_000002.png invalid"
# Create a 0-byte frame_000005.png to verify --resume re-renders empty files.
: > "$TMP/slice_frames/frame_000005.png"
"$BIN" film "$TMP/demo_film.json" "$TMP/slice_frames" --engine raster --width 96 --height 72 --start-frame 2 --end-frame 7 --resume > "$TMP/slice2.json"
grep -q '"frames":2' "$TMP/slice2.json" || fail "film slice2 frames mismatch: $(cat "$TMP/slice2.json")"
grep -q '"skipped_frames":3' "$TMP/slice2.json" || fail "film slice2 skipped_frames mismatch: $(cat "$TMP/slice2.json")"
[ -s "$TMP/slice_frames/frame_000005.png" ] || fail "resume did not re-render 0-byte frame_000005.png"
[ -s "$TMP/slice_frames/frame_000006.png" ] || fail "resume did not render frame_000006.png"
"$BIN" film "$TMP/demo_film.json" "$TMP/fast_still.png" --engine raster --shot 01 --frame 0 --width 96 --height 72 --fast-png --quiet
[ -s "$TMP/fast_still.png" ] || fail "fast-png still empty"
"$BIN" inspect "$TMP/fast_still.png" | grep -q '"format": "png"' || fail "fast-png still invalid"
pass "film --start-frame, --end-frame, --resume (skipped_frames + 0-byte rerender), and --fast-png"

# 22. Subcommand --help / -h returns 0 and does NOT record unknown-flag in fallback ledger
HELP_LEDGER="$TMP/help_fallbacks.jsonl"
rm -f "$HELP_LEDGER"
for sub in render build pathtrace inspect audit film shots; do
    BLENDER_BLOOD_FALLBACK_LOG="$HELP_LEDGER" "$BIN" "$sub" --help > "$TMP/help_$sub.txt" || fail "$sub --help exited non-zero"
    grep -q "USAGE:" "$TMP/help_$sub.txt" || fail "$sub --help missing USAGE"
done
BLENDER_BLOOD_FALLBACK_LOG="$HELP_LEDGER" "$BIN" render -h > "$TMP/help_short.txt" || fail "render -h exited non-zero"
[ ! -s "$HELP_LEDGER" ] || fail "subcommand --help polluted fallback ledger: $(cat "$HELP_LEDGER")"
pass "subcommand --help/-h exits 0 without polluting fallback ledger"

# 23. Distributed multi-worker film sharding (--cluster local:2 --cluster-chunk 2)
"$BIN" film "$TMP/demo_film.json" "$TMP/cluster_ref_frames" --engine raster --width 96 --height 72 --start-frame 0 --end-frame 12 --quiet
"$BIN" film "$TMP/demo_film.json" "$TMP/cluster_frames" --engine raster --width 96 --height 72 --cluster local:2 --cluster-chunk 2 > "$TMP/cluster_frames_report.json"
grep -q '"frames":12' "$TMP/cluster_frames_report.json" || fail "cluster frames count mismatch: $(cat "$TMP/cluster_frames_report.json")"
grep -q '"skipped_frames":0' "$TMP/cluster_frames_report.json" || fail "cluster skipped_frames mismatch: $(cat "$TMP/cluster_frames_report.json")"
grep -q '"speedup":' "$TMP/cluster_frames_report.json" || fail "cluster report missing speedup: $(cat "$TMP/cluster_frames_report.json")"
grep -q '"local#0"' "$TMP/cluster_frames_report.json" || fail "cluster report missing local#0: $(cat "$TMP/cluster_frames_report.json")"
grep -q '"local#1"' "$TMP/cluster_frames_report.json" || fail "cluster report missing local#1: $(cat "$TMP/cluster_frames_report.json")"
for idx in 000000 000001 000002 000003 000004 000005 000006 000007 000008 000009 000010 000011; do
    [ -s "$TMP/cluster_frames/frame_${idx}.png" ] || fail "missing cluster frame_${idx}.png"
    cmp -s "$TMP/cluster_ref_frames/frame_${idx}.png" "$TMP/cluster_frames/frame_${idx}.png" || fail "cluster frame_${idx}.png differs from single-worker render"
done

# --cluster + --resume skips all completed frames
"$BIN" film "$TMP/demo_film.json" "$TMP/cluster_frames" --engine raster --width 96 --height 72 --cluster local:2 --cluster-chunk 2 --resume > "$TMP/cluster_resume_report.json"
grep -q '"frames":0' "$TMP/cluster_resume_report.json" || fail "cluster resume frames mismatch: $(cat "$TMP/cluster_resume_report.json")"
grep -q '"skipped_frames":12' "$TMP/cluster_resume_report.json" || fail "cluster resume skipped_frames mismatch: $(cat "$TMP/cluster_resume_report.json")"

# --workers alias works cleanly
"$BIN" film "$TMP/demo_film.json" "$TMP/workers_frames" --engine raster --width 96 --height 72 --start-frame 0 --end-frame 4 --workers 2 --cluster-chunk 2 > "$TMP/workers_report.json"
grep -q '"frames":4' "$TMP/workers_report.json" || fail "workers alias frames mismatch: $(cat "$TMP/workers_report.json")"

# MP4 assembly parity vs single-worker render
if command -v ffmpeg >/dev/null 2>&1; then
    "$BIN" film "$TMP/demo_film.json" "$TMP/cluster_single.mp4" --engine raster --width 96 --height 72 --fast-mobile --quiet
    "$BIN" film "$TMP/demo_film.json" "$TMP/cluster_out.mp4" --engine raster --width 96 --height 72 --fast-mobile --cluster local:2 --cluster-chunk 2 > "$TMP/cluster_mp4_report.json"
    [ -s "$TMP/cluster_out.mp4" ] || fail "cluster_out.mp4 empty"
    grep -q '"frames":12' "$TMP/cluster_mp4_report.json" || fail "cluster mp4 frames mismatch: $(cat "$TMP/cluster_mp4_report.json")"
    if command -v ffprobe >/dev/null 2>&1; then
        ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of default=nw=1 "$TMP/cluster_single.mp4" > "$TMP/cluster_single_probe.txt"
        ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of default=nw=1 "$TMP/cluster_out.mp4" > "$TMP/cluster_out_probe.txt"
        diff -u "$TMP/cluster_single_probe.txt" "$TMP/cluster_out_probe.txt" || fail "cluster MP4 probe mismatch vs single-worker"
    fi
fi

# Negative checks for --cluster flags
if "$BIN" film "$TMP/demo_film.json" "$TMP/bad_cluster" --cluster "local:0" >/dev/null 2>&1; then fail "film accepted --cluster local:0"; fi
if "$BIN" film "$TMP/demo_film.json" "$TMP/bad_cluster" --cluster "local:2" --cluster-chunk 0 >/dev/null 2>&1; then fail "film accepted --cluster-chunk 0"; fi
if "$BIN" film "$TMP/demo_film.json" "$TMP/bad_cluster" --cluster "ssh://bad host" >/dev/null 2>&1; then fail "film accepted unsafe ssh host"; fi
pass "film --cluster local:2 sharding, resume, --workers alias, and MP4 parity"

# 24. Native BVH closest-point clearance subcommand + .blend inspect collections/shape_keys/packed_images
"$BIN" demo "$TMP/clr_ref.glb" --shape box
"$BIN" convert "$TMP/clr_ref.glb" "$TMP/clr_sep.glb" --scale 0.333333 --translate 1.5,0,0
"$BIN" convert "$TMP/clr_ref.glb" "$TMP/clr_pen.glb" --scale 0.333333 --translate 0.9,0,0

# Separated box: zero penetrations, positive min_signed_dist, valid +X normal, --per-vertex & --out
CLR_LEDGER="$TMP/clr_ledger.jsonl"
rm -f "$CLR_LEDGER"
BLENDER_BLOOD_FALLBACK_LOG="$CLR_LEDGER" "$BIN" clearance "$TMP/clr_sep.glb" "$TMP/clr_ref.glb" --json --threshold 0.1 --strict --per-vertex --out "$TMP/clr_sep.json" > "$TMP/clr_sep_stdout.json"
cmp -s "$TMP/clr_sep.json" "$TMP/clr_sep_stdout.json" || fail "clearance --out differs from stdout"
grep -q '"penetration_count": 0' "$TMP/clr_sep.json" || fail "expected 0 penetrations for separated boxes: $(cat "$TMP/clr_sep.json")"
grep -q '"passed": true' "$TMP/clr_sep.json" || fail "expected passed=true for separated boxes"
grep -q '"samples": \[' "$TMP/clr_sep.json" || fail "clearance --per-vertex missing samples array"
grep -q '"p01_signed_dist":' "$TMP/clr_sep.json" || fail "clearance missing p01_signed_dist"
grep -q '"p05_signed_dist":' "$TMP/clr_sep.json" || fail "clearance missing p05_signed_dist"
grep -q '"p50_signed_dist":' "$TMP/clr_sep.json" || fail "clearance missing p50_signed_dist"
grep -q '"min_hit_normal": \[1.000000,' "$TMP/clr_sep.json" || fail "expected +X hit normal: $(cat "$TMP/clr_sep.json")"

# Penetrating box: --strict must exit 1 with negative min_signed_dist
if "$BIN" clearance "$TMP/clr_pen.glb" "$TMP/clr_ref.glb" --strict > "$TMP/clr_pen.json"; then
    fail "clearance --strict should fail on penetrating meshes"
fi
grep -q '"passed": false' "$TMP/clr_pen.json" || fail "expected passed=false on penetrating boxes"
grep -q '"penetration_count": [1-9]' "$TMP/clr_pen.json" || fail "expected >0 penetrations: $(cat "$TMP/clr_pen.json")"
grep -q '"min_signed_dist": -' "$TMP/clr_pen.json" || fail "expected negative min_signed_dist: $(cat "$TMP/clr_pen.json")"

# Threshold violation fails with --strict even without penetration
if "$BIN" clearance "$TMP/clr_sep.glb" "$TMP/clr_ref.glb" --threshold 1.0 --strict > "$TMP/clr_thr.json"; then
    fail "clearance --strict should fail when min_signed_dist < threshold"
fi
grep -q '"below_threshold_count": [1-9]' "$TMP/clr_thr.json" || fail "expected below_threshold_count > 0"

# .blend inspect includes collections, shape_keys, packed_images, image_details
BLENDER_BLOOD_FALLBACK_LOG="$CLR_LEDGER" "$BIN" inspect "$TMP/authored.blend" > "$TMP/blend_inspect_ext.json"
grep -q '"collections": \[' "$TMP/blend_inspect_ext.json" || fail "blend inspect missing collections field"
grep -q '"shape_keys": \[' "$TMP/blend_inspect_ext.json" || fail "blend inspect missing shape_keys field"
grep -q '"packed_images":' "$TMP/blend_inspect_ext.json" || fail "blend inspect missing packed_images field"
grep -q '"image_details": \[' "$TMP/blend_inspect_ext.json" || fail "blend inspect missing image_details field"

# clearance --help and negative checks (missing args, unknown flag, bad threshold, missing collection/shape-key)
BLENDER_BLOOD_FALLBACK_LOG="$CLR_LEDGER" "$BIN" clearance --help > "$TMP/help_clearance.txt"
grep -q "clearance" "$TMP/help_clearance.txt" || fail "clearance --help missing clearance"
if "$BIN" clearance >/dev/null 2>&1; then fail "clearance accepted missing args"; fi
if "$BIN" clearance "$TMP/clr_sep.glb" >/dev/null 2>&1; then fail "clearance accepted single mesh"; fi
if "$BIN" clearance "$TMP/clr_sep.glb" "$TMP/clr_ref.glb" --threshold nan >/dev/null 2>&1; then fail "clearance accepted nan threshold"; fi
if "$BIN" clearance "$TMP/authored.blend" "$TMP/clr_ref.glb" --collection NoSuchCollection >/dev/null 2>&1; then fail "clearance accepted unknown collection"; fi
if "$BIN" convert "$TMP/authored.blend" "$TMP/sk_fail.glb" --shape-key NoSuchKey=1.0 >/dev/null 2>&1; then fail "convert accepted unknown shape key"; fi
if "$BIN" convert "$TMP/authored.blend" "$TMP/sk_bad.glb" --shape-key BadSyntax >/dev/null 2>&1; then fail "convert accepted malformed --shape-key"; fi
[ ! -s "$CLR_LEDGER" ] || fail "clearance/inspect polluted fallback ledger: $(cat "$CLR_LEDGER")"
pass "BVH clearance CLI, .blend inspect collections/shape_keys/packed_images, and validation"

echo "==> ALL $PASS CLI E2E TESTS PASSED!"
