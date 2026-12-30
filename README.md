# blender-blood

Clean-room, hyper-optimized 3D asset pipeline, Metal/CPU path tracer, cinematic film engine, and headless **Blender** CLI replacement written in **Blood v0.0.26** — compiling to a single ~2.5 MB native binary with zero Python and zero heavy C++ runtime dependencies.

## Features

- **Multi-Format 3D Parsers & Exporters (Pure Blood):**
  - **glTF 2.0 / GLB (`.glb`, `.gltf`):** full binary GLB & JSON glTF reader + GLB writer (meshes, accessors, bufferViews, component types `i8`/`u8`/`i16`/`u16`/`u32`/`f32`, PBR materials, hierarchical node TRS/matrix transforms, skins/joints/inverseBindMatrices, animations, `data:` base64 URIs & external `.bin` buffers).
  - **Wavefront OBJ + MTL (`.obj`, `.mtl`):** fast streaming parser & exporter with n-gon fan triangulation, negative relative indices, groups/objects, and companion `.mtl` materials.
  - **STL & PLY (`.stl`, `.ply`):** binary & ASCII STL (including `"solid"`-prefixed binary detection and vertex welding) and ASCII / binary LE / binary BE PLY readers & binary exporters.
  - **Binary FBX (`.fbx`):** Kaydara FBX binary 7.x parser (32-bit & 64-bit offsets, raw and zlib-compressed typed arrays, Geometry vertices/polygonVertexIndex fan triangulation/normals/UVs, `LimbNode` skeleton hierarchy & `Connections`, plus minimal FBX 7.4 export).
  - **Blender `.blend` Binary & SDNA Inspector (`.blend`):** native `BLENDER` magic parser supporting uncompressed, gzip, and Zstandard (including seekable multi-frame) `.blend` files across classic 12-byte (32/64-bit, LE/BE) and Blender 5.0+ 17-byte `LargeBHead8` headers. Parses `DNA1` SDNA structs/fields dynamically to report scenes, objects, meshes (vertex & face counts), armatures, materials, images, cameras, lights, actions, and render frame ranges in milliseconds without launching Blender.
- **Fast Geometry & Asset Processing Engine:**
  - `inspect` / `audit`: JSON report of vertex/triangle counts, bounding box/extents, surface area, signed volume, UV coverage & OOB checks, degenerate triangles, boundary & non-manifold edges, watertightness, bone hierarchy depth, animation clip counts & names (`animation_names`), material/texture slots, and CI triangle-budget gating (`--max-tris N` exits `1` on violation).
  - `convert`: instant cross-format conversion across GLB, standalone base64 `.gltf`, OBJ, STL, PLY, FBX (input), and `.blend` (input with packed PNG textures + output SDNA container), with `--scale`, `--translate X,Y,Z`, `--rotate X,Y,Z`, `--axis zup-to-yup|yup-to-zup`, `--center`, `--ground`, `--recompute-normals`, `--flip-winding`, and `--triangulate`.
  - `merge`: combine multiple 3D assets (including `.blend`) into a single GLB/glTF/OBJ/STL/PLY/`.blend`, remapping materials and submesh ranges.
  - `fallback-stats` / `gaps`: inspect or clear the sanitized JSONL ledger of unsupported features, blocked `bpy` scripts, and explicit upstream bypasses (`--json`, `--clear`).
  - `decimate` / `lod`: Garland-Heckbert **Quadric Error Metric (QEM)** edge-collapse mesh decimator with boundary preservation, normal-flip rejection, UV interpolation, `--ratio` / `--target-tris`, and multi-LOD batch generation (`--lods 0.5,0.25,0.1`).
  - `render` / `turntable` / `shots` / `card`: pure-Blood headless **PBR (GGX + clearcoat) + 3×3/5×5 PCF shadow map + ground contact shadow + 8-tap SSAO + dual Fresnel rim-lights + Radiance `.hdr`/procedural studio IBL (SH9 diffuse + rough specular) + ACES tonemapping** software rasterizer producing RFC 2083 PNGs, atmospheric studio hero/shop cards, transparent RGBA cutouts, multi-size batch exports, or multi-angle contact sheets in tens of milliseconds, with optional `--anim <name> --frame <f>` posed animation evaluation on `.glb`/`.gltf` and author scene `.json`.
- **Safe Blender CLI Drop-In Compatibility:**
  - Supports `--version`, `--help`, and `-b <scene.blend>` instant SDNA inspection.
  - Automatic silent fallback to upstream Blender is **disabled** by default: unrequested `-P`/`--python`/`--python-expr`/`-f`/`-a` or unsupported upstream flags fail loudly (exit `1`), log to the fallback ledger, and direct callers to native subcommands. Opt-in pre-run `execv` handoff requires `--allow-upstream` or `BLOOD_ALLOW_UPSTREAM=1` plus a nonblank `BLOOD_FALLBACK_REASON` (never re-runs after side effects).

## Native scene authoring (`build`)

```bash
blender-blood build scene.json out.glb --summary
blender-blood build scene.json out.glb --anim Wave --frame 15 --summary
blender-blood build scene.json out.obj --pose pose.json --write-textures textures/ --summary
blender-blood build scene.json out.blend --summary
```

- Builds procedural and raw scenes natively in Blood from declarative JSON without launching Blender: primitives (`box`, `sphere`, `torus`, `cylinder`, `plane`), raw n-gon meshes, concave-capable ear-clipped **extruded 2D profiles** with multi-segment rounded/chamfered bevels and dedicated bevel material slots, **multi-ring lofted shells**, and seated **relief shells**.
- Supports **UV projection** (`box` 3×2 atlas with padding, `planar`, `cylindrical`), **authored corner normals** with sharp crease-angle splitting and area-weighted (`weighted_normals`) plane weighting, **Principled BSDF materials** (`base_color`, `metallic`, `roughness`, `coat_weight`, `coat_roughness`, `emissive`, `emissive_strength`, `alpha_mode`, `double_sided`), and **packed PNG textures** from disk paths, base64 strings, or built-in procedural generators (`checker`, `grid`, `solid`).
- Evaluates **rigid parent chains, bone attachment, keyframe animations (`animations[]`), and Linear Blend Skinning (LBS)** from inline `poses`, `--pose pose.json`, or `--anim <name> --frame <f>` (linear interpolation for position/scale, shortest-arc slerp for quaternion rotations). Exports `.glb` (embedded PNGs, `KHR_materials_clearcoat`, `emissiveFactor`, `JOINTS_0`/`WEIGHTS_0`/`skins`, computed `inverseBindMatrices`, glTF 2.0 `animations[]` when exporting unbaked `.glb`, authored corner normals), `.obj` + companion `.mtl`, `.stl`, `.ply`, and compact 64-bit LE `.blend` SDNA containers with packed PNG blocks (inspectable directly by `blender-blood inspect`).

## Weighted reduction and pose checks

```bash
blender-blood decimate source.glb reduced.glb --target-tris 4000 --silhouette 8 --view 0,0,1
blender-blood decimate parts.obj reduced.obj --budgets 900,300 --weights weights.txt
blender-blood sweep reduced.glb --views 12 --against joint.glb --clearance 0.02 --strict
blender-blood sweep pose0.glb pose1.glb --against joint0.glb --against joint1.glb --elevation 20
blender-blood sweep folded.obj --repair cleaned.obj --sliver 0.01
```

- Choose one of `--target-tris`, `--ratio` or `--budgets`. Budgets are positive triangle ceilings in imported submesh order (OBJ groups or glTF primitives). An unreachable ceiling or empty result fails before writing.
- Supply one whitespace-separated nonnegative weight per **imported** vertex, including split corners, in importer order. Zero leaves the plane error unchanged. Protection adds area-weighted point constraints. The silhouette term is `strength * (1 - abs(dot(normal, view)))^4` for each incident face. The default view is +Z and default strength is zero.
- The reducer tracks original triangle corners and edge-connected UV charts within each material. It keeps the surviving endpoint normal when it belongs to the chart and faces the output hemisphere, then tries the original corner and finally the geometric face normal. Use OBJ or GLB for normal and UV output. The result is a static mesh.
- Pass **baked** frame meshes in playback order, all in the same coordinate space. Supply one obstacle for the whole sequence or one per frame. Consecutive identical surface paths reuse geometry and view results. Embedded animation clips and skinning are not evaluated. Clearance counts surface triangle pairs at or below the specified distance in mesh units, including contact at zero. It does not classify solid containment.
- Each JSON array entry describes one input frame. Self-intersections count unordered pairs within vertex-connected components using exact position welding across seams, BVH pruning and floating-point triangle tests. Mere shared-edge or shared-vertex contact is excluded. Fold detection requires adjacent faces bent back past a cosine of 0.95 and a thinner face with altitude / longest edge at or below `--sliver` (default 0.01). Single-frame `--repair` drops those thin faces, zero-area faces and faces with nonfinite positions, then compacts the mesh. It can leave openings. Reports and exit status describe the input, so sweep the output again.
- Each frame has `--views` evenly spaced azimuths from +Z around Y (default 12), at `--elevation` degrees (default 0). Orthographic depth tests count visible backface pixels and enclosed background pixels at `--size` square resolution (default 128). Intentional openings also count. Subpixel defects may be missed. Nonfinite positions skip rasterization.
- `--strict` returns 1 for geometry findings, clearance violations, reversed normals, backfaces, enclosed background or empty views. Without it the report is informational. Invalid sweep arguments or unreadable meshes return 2.
- Run `./scripts/bench_sweep.sh` for weighted QEM from 16,384 to 4,000 triangles and 39 × 12 views with moving obstacles. The timer excludes fixture generation and baking. It includes loading the baked frames, geometry queries, rasterization and JSON output.

## Benchmarks (Apple M5 Max, 16,384-tri Mesh)

Measured with `./scripts/bench.sh` against Blender 5.2.1 LTS (`build/blender-blood`, 1.0 MB native ARM64):

| Operation | `blender-blood` | Blender 5.2.1 LTS | Speedup |
|---|---:|---:|---:|
| `inspect .blend` (Zstd + SDNA) | **11 ms** | 579 ms | **52.6x** |
| `inspect .glb` (mesh / UV / manifold audit) | **11 ms** | 713 ms | **64.8x** |
| `convert` GLB → OBJ (`--ground --normals`) | **22 ms** | 618 ms | **28.1x** |
| `decimate` QEM (16,384 → 4,000 tris) | **29 ms** | 633 ms | **21.8x** |
| `render` 512×512 PNG (PBR + shadow + SSAO) | **33 ms** | 1,417 ms | **42.9x** |
| `turntable` 4-view contact-sheet PNG (642×642) | **43 ms** | — | — |

## Quick Start

```bash
# Build release binary (--opt 3, BLOOD_CPU=native)
./scripts/build.sh

# Run Blood unit tests & end-to-end CLI tests
blood check && blood lint && blood test
./scripts/test_cli.sh

# Atomic install to ~/.local/bin/blender-blood (does NOT modify existing blender binaries)
./scripts/install.sh

# Windows x86_64 native build (with optional RTX CUDA PTX / Vulkan SPIR-V kernels)
pwsh -File ./scripts/build_windows.ps1 -CudaArch sm_86 -Install

# Cross-compile-check Windows x86_64 C shims/backends from macOS/Linux (MinGW-w64)
./scripts/check_windows.sh

# Probe CPU thread backend & CUDA/Vulkan devices, and benchmark multi-core scaling
blender-blood gpu-info --json
./scripts/bench_mt.sh
```

## CLI Usage

```bash
# Inspect / audit any supported 3D asset or .blend file
blender-blood inspect scene.blend
blender-blood audit model.glb --max-tris 8000

# Convert with transforms (including .blend input/output and standalone .gltf)
blender-blood convert model.fbx model.glb --scale 0.01 --axis zup-to-yup --ground --recompute-normals
blender-blood convert scene.blend scene.glb
blender-blood convert model.glb model.gltf

# Merge multiple assets into a single GLB
blender-blood merge combined.glb part_a.obj part_b.blend --ground --recompute-normals

# Inspect or clear recorded unsupported flags, bpy scripts, and upstream bypasses
blender-blood fallback-stats --json
blender-blood gaps --clear

# QEM decimation & batch LODs
blender-blood decimate highpoly.glb midpoly.glb --target-tris 4000
blender-blood lod highpoly.glb out/asset --lods 0.5,0.25,0.1 --format glb

# Headless PBR + shadow + SSAO single render & 4-view turnaround sheet
blender-blood render model.glb preview.png --width 512 --height 512 --angle 35 --elevation 20
blender-blood render model.glb studio.png --preset warm --width 512 --height 640
blender-blood turntable model.glb turnaround.png --width 320 --height 320 --views 4

# Studio card pipeline (HDRI/procedural IBL, 3-point + dual-rim rig, atmospheric backdrop, reflective floor, transparent cutout, multi-size batch)
blender-blood card model.glb out_cards/ --preset dramatic --sizes hero,shop,square,icon
blender-blood card model.glb hero.png --hdr studio.hdr --floor-reflect 0.5 --floor-roughness 0.18
blender-blood card model.glb cutout.png --preset studio --transparent --no-floor --width 1024 --height 1280

# Multi-shot cinematic film sequencer & renderer (zero Python/bpy)
blender-blood film-demo demo_film.json --width 540 --height 960 --fps 24 --frames 72
blender-blood film demo_film.json lookdev.png --engine mt --gpu auto --shot 01 --frame 0
blender-blood film demo_film.json film.mp4 --engine raster --audio score.wav --fast-mobile
# Explicit CRF selects x264 for exact rate control, including with ffmpeg-blood on PATH.
# Omit it to allow automatic encoder selection. The fixed-bitrate --fast-mobile mode is separate.
blender-blood film demo_film.json master.mp4 --engine mt --crf 15 --audio score.wav --audio-bitrate 256k

# Drop-in Blender CLI compatibility
blender-blood -b scene.blend
blender-blood -b scene.blend -P custom_script.py   # fails loudly (exit 1); opt in with BLOOD_ALLOW_UPSTREAM=1 + BLOOD_FALLBACK_REASON
```

### Environment Controls

- `BLENDER_BLOOD_REAL_BIN=/path/to/Blender` — explicit upstream Blender path for opted-in pre-run `execv` fallback.
- `BLENDER_BLOOD_THREADS=<N>` — override CPU worker thread count for `mt-render` (default: all logical cores via `pthreads` on macOS/Linux or Win32 threads on Windows).
- `BLENDER_BLOOD_GPU=<auto|cpu|cuda|vulkan>` — select compute backend (default: `auto`, runtime-loads CUDA PTX via `nvcuda.dll`/`libcuda.so.1` when present, with automatic multi-threaded CPU fallback).
- `BLENDER_BLOOD_PTX_PATH=<path/to/pt_bvh.ptx>` — optional path to compiled CUDA PTX kernel (e.g. `nvcc -ptx -O3 -arch=sm_86 c/kernels/pt_bvh.cu -o pt_bvh.ptx` for RTX 30xx GPUs).
- `BLENDER_BLOOD_SPV_PATH=<path/to/pt_bvh.spv>` — optional path to compiled Vulkan SPIR-V kernel (`glslangValidator -V c/kernels/pt_bvh.comp -o pt_bvh.spv`).
- `BLENDER_BLOOD_FALLBACK_LOG=<path|0|off|false>` — override or disable the sanitized JSONL fallback/gap ledger (default: `$XDG_CACHE_HOME/blender-blood/fallbacks.jsonl`, then `$HOME/.cache/blender-blood/fallbacks.jsonl`, then `%LOCALAPPDATA%\blender-blood\fallbacks.jsonl` on Windows, then `/tmp/blender-blood-cache/fallbacks.jsonl`). Auto-rotates to `<path>.1` at ~1 MiB. Records only UTC unix timestamp, tool, mode (`unsupported`, `bpy-script`, `explicit-bypass`), reason, sanitized flag/extension summary, and elapsed microseconds — never full paths, script source, args after `--`, or secrets.
- Automatic silent fallback to upstream Blender is **disabled** by default: unrequested `-P`/`--python` or unsupported Blender CLI flags exit `1`, log to the fallback ledger, and direct callers to native subcommands (`build`, `shots`, `blend-audit`, `reel`, `render`, `compare`, `sheet`, `inspect`, `sweep`, `convert`, `merge`).
- To explicitly opt into upstream Blender when unavoidable, pass `--allow-upstream` or set `BLOOD_ALLOW_UPSTREAM=1` (or `BLENDER_BLOOD_PASSTHROUGH=1`) **and** provide a nonblank `BLOOD_FALLBACK_REASON`. For example: `BLOOD_ALLOW_UPSTREAM=1 BLOOD_FALLBACK_REASON="compare renderer output" blender-blood --version`. Each opted-in handoff logs to both the fallback ledger and `~/.local/state/blood-usage.jsonl` (or `BLOOD_USAGE_LOG`). Keep reasons free of sensitive information. Logging failures warn on stderr and allow the opted-in handoff to proceed.

## Architecture

| Module | Responsibility |
|---|---|
| `src/math3d.blood` | `Vec2`/`Vec3`/`Quat`/`Mat4`/`Aabb`, binary endian & IEEE-754 float codecs, ACES/sRGB |
| `src/mesh.blood` | Canonical `Mesh`/`Material`/`Bone`/`AnimationClip` IR, transforms, procedural fixtures |
| `src/fmt_gltf.blood` | glTF 2.0 & binary GLB reader/writer (nodes, PBR, skins, animations, base64 URIs) |
| `src/fmt_obj.blood` | Streaming Wavefront OBJ + MTL parser & exporter |
| `src/fmt_stl_ply.blood` | Binary/ASCII STL (welded) & ASCII/binary PLY readers/exporters |
| `src/fmt_fbx.blood` | Kaydara FBX binary 7.x parser (raw & zlib arrays, `LimbNode` hierarchy) |
| `src/fmt_blend.blood` | `.blend` binary scanner (raw/gzip/zstd, classic 12-byte & 5.0+ 17-byte `LargeBHead8`, SDNA) |
| `src/audit.blood` | Geometry/UV/manifold/watertightness/rig audit engine + JSON reporter |
| `src/decimate.blood` | Weighted QEM reduction and corner normal transfer |
| `src/spatial.blood` | Component-aware BVH, fold checks and surface clearance |
| `src/sweep.blood` | Orthographic winding and enclosed background tests |
| `src/render.blood` | Pure-Blood PBR + clearcoat GGX + IBL + PCF shadow map + SSAO + rim-light rasterizer & RFC 2083 PNG codec |
| `src/ibl.blood` | Pure-Blood Radiance `.hdr` (RGBE) loader/writer, SH9 diffuse irradiance baker & procedural studio softbox IBL generator |
| `src/card.blood` | Studio card pipeline (3pt+dual-rim rigs, atmospheric radial glow/fog backdrop, reflective floor, transparent RGBA cutout, batch sizes) |
| `src/author.blood` | Declarative scene builder (bevel/loft/relief, UVs, weighted corner normals, PBR+PNG, FK/LBS pose) |
| `src/blend_write.blood` | Compact 64-bit LE `.blend` SDNA writer with packed PNG image blocks |
| `src/fallback_ledger.blood` | Sanitized JSONL fallback/gap ledger, rotation, and `fallback-stats`/`gaps` CLI |
| `src/render_backend.blood` | Portable thread-pool/tile scheduler, `mt-render` BVH path trace, and `gpu-info` probe |
| `src/film.blood` | Declarative multi-shot cinematic film sequencer, per-object filtering & hierarchical `object_tracks`, letterbox `matte`, cached PNG RGBA `overlays`, keyframe tracks, `bulb_grid` marquee expansion, volumetric haze, post-FX (including fast separable bloom), camera DoF parameters, packed texture pool helper, raw-RGBA `ffmpeg` streaming, and `film-demo` |
| `src/cli.blood` | Subcommand handlers & side-effect-safe pre-run dispatch planner |
| `c/sys_shim.c` | Portable C shim for `execv`/`_spawnvp`, Win32/POSIX stdin pipes, CPU count, and executable probe |
| `c/render_mt.c` | Work-stealing `pthreads`/Win32 tile scheduler, BVH builder, and CPU path-trace kernel |
| `c/gpu_backend.c` | Zero-SDK runtime dynamic loader for CUDA PTX & Vulkan compute probe with CPU fallback |
| `c/kernels/pt_bvh.{cu,comp}` | Optional RTX CUDA (`sm_86`) and Vulkan GLSL 450 BVH path-tracing kernels |

## License

MIT — see [LICENSE](LICENSE).
