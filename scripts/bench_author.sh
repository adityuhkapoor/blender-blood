#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$ROOT/build/blender-blood}"

if [ ! -x "$BIN" ]; then
    BLOOD_BIN="${BLOOD_BIN:-$HOME/.blood/bin/blood}" "$ROOT/scripts/build.sh"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/scene.json" << 'EOF'
{
  "name": "BenchScene",
  "frame_start": 1,
  "frame_end": 24,
  "materials": [
    {
      "name": "SatinWhite",
      "base_color": [0.84, 0.88, 0.94, 1.0],
      "metallic": 0.22,
      "roughness": 0.28,
      "coat_weight": 0.25,
      "coat_roughness": 0.19,
      "procedural_texture": {
        "kind": "grid",
        "width": 128,
        "height": 128,
        "color_a": [220, 228, 240, 255],
        "color_b": [42, 52, 70, 255],
        "scale": 16,
        "line_width": 2
      }
    },
    {
      "name": "PolishedEdge",
      "base_color": [0.68, 0.78, 0.92, 1.0],
      "metallic": 0.55,
      "roughness": 0.20,
      "coat_weight": 0.35,
      "coat_roughness": 0.15
    }
  ],
  "bones": [
    { "name": "Root", "parent": -1, "translation": [0, 0, 0] },
    { "name": "Upper", "parent": 0, "translation": [0, 1.2, 0], "rotation_euler_deg": [0, 15, 0] }
  ],
  "objects": [
    {
      "name": "PlateA",
      "kind": "extrude",
      "profile": [[-0.5,-0.5],[0.5,-0.5],[0.5,0.5],[-0.5,0.5]],
      "axis": "z",
      "min_d": -0.05,
      "max_d": 0.12,
      "bevel_offset": 0.025,
      "bevel_segments": 3,
      "bevel_profile": 0.55,
      "material_idx": 0,
      "bevel_material": 1,
      "uv_project": "box",
      "uv_padding": 0.04,
      "weighted_normals": true,
      "crease_deg": 45,
      "parent_bone": "Upper"
    },
    {
      "name": "ReliefB",
      "kind": "relief",
      "contour": [[-0.25,-0.25],[0.25,-0.25],[0.25,0.25],[-0.25,0.25]],
      "axis": "y",
      "base_d": 0.12,
      "rim_height": 0.015,
      "cap_height": 0.025,
      "back_depth": 0.01,
      "inset": 0.02,
      "material_idx": 0,
      "rim_material": 1,
      "uv_project": "box",
      "weighted_normals": true,
      "parent_bone": "Upper"
    },
    {
      "name": "CoreSphere",
      "kind": "sphere",
      "radius": 0.45,
      "rings": 32,
      "sectors": 64,
      "material_idx": 0,
      "parent_bone": "Root"
    }
  ]
}
EOF

echo "==> Benchmarking native blender-blood build..."
for fmt in glb obj blend; do
    t0="$(perl -MTime::HiRes=time -e 'printf "%.0f\n", time()*1000')"
    "$BIN" build "$TMP/scene.json" "$TMP/out.$fmt" --summary > "$TMP/out_$fmt.json"
    t1="$(perl -MTime::HiRes=time -e 'printf "%.0f\n", time()*1000')"
    echo "  build -> .$fmt: $((t1 - t0)) ms  $(cat "$TMP/out_$fmt.json")"
done
