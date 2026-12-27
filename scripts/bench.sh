#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$ROOT/build/blender-blood}"

if [ ! -x "$BIN" ]; then
    "$ROOT/scripts/build.sh"
fi

REAL_BLENDER="${BLENDER_BLOOD_REAL_BIN:-}"
if [ -z "$REAL_BLENDER" ]; then
    for cand in /Applications/Blender.app/Contents/MacOS/Blender /opt/homebrew/bin/blender /usr/local/bin/blender /usr/bin/blender; do
        if [ -x "$cand" ]; then
            REAL_BLENDER="$cand"
            break
        fi
    done
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

now_ms() {
    # Portable high-res millisecond clock without Python
    perl -MTime::HiRes=time -e 'printf "%.0f\n", time()*1000'
}

time_cmd_ms() {
    local t0 t1
    t0="$(now_ms)"
    "$@" >/dev/null 2>&1
    t1="$(now_ms)"
    echo $((t1 - t0))
}

echo "================================================================"
echo " blender-blood Benchmark Suite"
echo "================================================================"
echo "Binary:   $BIN ($(ls -lh "$BIN" | awk '{print $5}'))"
echo "CPU:      $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
if [ -n "$REAL_BLENDER" ]; then
    echo "Baseline: $REAL_BLENDER ($("$REAL_BLENDER" --version 2>/dev/null | head -n 1))"
else
    echo "Baseline: upstream Blender not installed (reporting native timings)"
fi
echo ""

# Generate synthetic 16,256-triangle torus GLB + 1,000-triangle sphere GLB
"$BIN" demo "$TMP/torus_16k.glb" --shape torus --rings 64 --sectors 128
"$BIN" demo "$TMP/sphere_2k.glb" --shape sphere --rings 32 --sectors 48
"$BIN" convert "$TMP/torus_16k.glb" "$TMP/torus_16k.obj"

# Warm filesystem cache
"$BIN" inspect "$TMP/torus_16k.glb" >/dev/null

# 1. Inspect GLB (16,384 tris)
BB_INSPECT="$(time_cmd_ms "$BIN" inspect "$TMP/torus_16k.glb")"
# 2. Convert GLB -> OBJ (16,384 tris)
BB_CONVERT="$(time_cmd_ms "$BIN" convert "$TMP/torus_16k.glb" "$TMP/out.obj" --ground --recompute-normals)"
# 3. QEM Decimate 16,384 -> 4,000 tris
BB_DECIMATE="$(time_cmd_ms "$BIN" decimate "$TMP/torus_16k.glb" "$TMP/dec4k.glb" --target-tris 4000)"
# 4. Headless PBR + Shadow + SSAO 512x512 Render PNG (16k tris)
BB_RENDER="$(time_cmd_ms "$BIN" render "$TMP/torus_16k.glb" "$TMP/render_512.png" --width 512 --height 512)"
# 5. 4-View Turnaround Contact Sheet PNG (4x 320x320 = 642x642, 16k tris)
BB_TURN="$(time_cmd_ms "$BIN" turntable "$TMP/torus_16k.glb" "$TMP/turn_4v.png" --width 320 --height 320 --views 4)"

printf "%-42s %10s\n" "Benchmark (16,384-tri synthetic mesh)" "blender-blood"
printf "%-42s %10s\n" "------------------------------------------" "-------------"
printf "%-42s %8d ms\n" "inspect GLB (full manifold/UV/bbox audit)" "$BB_INSPECT"
printf "%-42s %8d ms\n" "convert GLB -> OBJ (--ground --normals)" "$BB_CONVERT"
printf "%-42s %8d ms\n" "decimate QEM (16,384 -> 4,000 tris)" "$BB_DECIMATE"
printf "%-42s %8d ms\n" "render 512x512 PNG (PBR+shadow+SSAO)" "$BB_RENDER"
printf "%-42s %8d ms\n" "turntable 4-view PNG (642x642 contact)" "$BB_TURN"

if [ -n "$REAL_BLENDER" ]; then
    echo ""
    echo "==> Running upstream Blender head-to-head comparison..."

    # Generate a real .blend file containing the same 16,384-tri mesh via upstream Blender
    "$REAL_BLENDER" -b --factory-startup --python-expr \
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath='$TMP/torus_16k.glb'); bpy.ops.wm.save_as_mainfile(filepath='$TMP/scene_16k.blend', compress=True)" \
        >/dev/null 2>&1

    BB_BLEND="$(time_cmd_ms "$BIN" inspect "$TMP/scene_16k.blend")"
    BL_INSPECT="$(time_cmd_ms "$REAL_BLENDER" -b --factory-startup --python-expr \
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath='$TMP/torus_16k.glb'); print(sum(len(m.polygons) for m in bpy.data.meshes))")"
    BL_BLEND="$(time_cmd_ms "$REAL_BLENDER" -b "$TMP/scene_16k.blend" --python-expr \
        "import bpy; print(len(bpy.data.objects), len(bpy.data.meshes))")"
    BL_CONVERT="$(time_cmd_ms "$REAL_BLENDER" -b --factory-startup --python-expr \
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath='$TMP/torus_16k.glb'); bpy.ops.wm.obj_export(filepath='$TMP/bl_out.obj')")"
    BL_DECIMATE="$(time_cmd_ms "$REAL_BLENDER" -b --factory-startup --python-expr \
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath='$TMP/torus_16k.glb'); obj=[o for o in bpy.data.objects if o.type=='MESH'][0]; m=obj.modifiers.new('Dec','DECIMATE'); m.ratio=0.25; bpy.context.view_layer.objects.active=obj; bpy.ops.object.modifier_apply(modifier='Dec'); bpy.ops.export_scene.gltf(filepath='$TMP/bl_dec.glb')")"
    BL_RENDER="$(time_cmd_ms "$REAL_BLENDER" -b "$TMP/scene_16k.blend" --python-expr \
        "import bpy; s=bpy.context.scene; s.render.resolution_x=512; s.render.resolution_y=512; s.render.filepath='$TMP/bl_512.png'; cam_d=bpy.data.cameras.new('C'); cam=bpy.data.objects.new('C',cam_d); s.collection.objects.link(cam); cam.location=(2.5,-2.5,1.8); s.camera=cam; bpy.ops.render.render(write_still=True)")"

    speedup() {
        local fast="$1" slow="$2"
        if [ "$fast" -le 0 ]; then fast=1; fi
        perl -e "printf '%.1fx', $slow / $fast"
    }

    echo ""
    printf "%-34s %14s %14s %10s\n" "Operation (16,384 tris)" "blender-blood" "Blender LTS" "Speedup"
    printf "%-34s %14s %14s %10s\n" "----------------------------------" "--------------" "--------------" "----------"
    printf "%-34s %11d ms %11d ms %10s\n" "inspect .blend (Zstd + SDNA)" "$BB_BLEND" "$BL_BLEND" "$(speedup "$BB_BLEND" "$BL_BLEND")"
    printf "%-34s %11d ms %11d ms %10s\n" "inspect .glb (mesh/UV/manifold)" "$BB_INSPECT" "$BL_INSPECT" "$(speedup "$BB_INSPECT" "$BL_INSPECT")"
    printf "%-34s %11d ms %11d ms %10s\n" "convert GLB -> OBJ" "$BB_CONVERT" "$BL_CONVERT" "$(speedup "$BB_CONVERT" "$BL_CONVERT")"
    printf "%-34s %11d ms %11d ms %10s\n" "decimate QEM (16k -> 4k tris)" "$BB_DECIMATE" "$BL_DECIMATE" "$(speedup "$BB_DECIMATE" "$BL_DECIMATE")"
    printf "%-34s %11d ms %11d ms %10s\n" "headless render 512x512 PNG" "$BB_RENDER" "$BL_RENDER" "$(speedup "$BB_RENDER" "$BL_RENDER")"
fi
