# blender-blood

Clean-room, hyper-optimized 3D asset pipeline and headless Blender CLI accelerator written in **Blood v0.0.24** — compiling to a single ~1.0 MB native binary with zero Python and zero heavy C++ runtime dependencies.

## Features

- **Multi-Format 3D Parsers & Exporters (Pure Blood):**
  - **glTF 2.0 / GLB (`.glb`, `.gltf`):** full binary GLB & JSON glTF reader + GLB writer (meshes, accessors, bufferViews, component types `i8`/`u8`/`i16`/`u16`/`u32`/`f32`, PBR materials, hierarchical node TRS/matrix transforms, skins/joints/inverseBindMatrices, animations, `data:` base64 URIs & external `.bin` buffers).
  - **Wavefront OBJ + MTL (`.obj`, `.mtl`):** fast streaming parser & exporter with n-gon fan triangulation, negative relative indices, groups/objects, and companion `.mtl` materials.
  - **STL & PLY (`.stl`, `.ply`):** binary & ASCII STL (including `"solid"`-prefixed binary detection and vertex welding) and ASCII / binary LE / binary BE PLY readers & binary exporters.
  - **Binary FBX (`.fbx`):** Kaydara FBX binary 7.x parser (32-bit & 64-bit offsets, raw and zlib-compressed typed arrays, Geometry vertices/polygonVertexIndex fan triangulation/normals/UVs, `LimbNode` skeleton hierarchy & `Connections`, plus minimal FBX 7.4 export).
  - **Blender `.blend` Binary & SDNA Inspector (`.blend`):** native `BLENDER` magic parser supporting uncompressed, gzip, and Zstandard (including seekable multi-frame) `.blend` files across classic 12-byte (32/64-bit, LE/BE) and Blender 5.0+ 17-byte `LargeBHead8` headers. Parses `DNA1` SDNA structs/fields dynamically to report scenes, objects, meshes (vertex & face counts), armatures, materials, images, cameras, lights, actions, and render frame ranges in milliseconds without launching Blender.
- **Fast Geometry & Asset Processing Engine:**
  - `inspect` / `audit`: JSON report of vertex/triangle counts, bounding box/extents, surface area, signed volume, UV coverage & OOB checks, degenerate triangles, boundary & non-manifold edges, watertightness, bone hierarchy depth, material/texture slots, and CI triangle-budget gating (`--max-tris N` exits `1` on violation).
  - `convert`: instant cross-format conversion with `--scale`, `--center`, `--ground`, `--recompute-normals`, `--flip-winding`, and `--triangulate`.
  - `decimate` / `lod`: Garland-Heckbert **Quadric Error Metric (QEM)** edge-collapse mesh decimator with boundary preservation, normal-flip rejection, UV interpolation, `--ratio` / `--target-tris`, and multi-LOD batch generation (`--lods 0.5,0.25,0.1`).
  - `render` / `turntable`: pure-Blood headless **PBR (GGX) + 3×3 PCF shadow map + ground contact shadow + 8-tap SSAO + Fresnel rim-light + ACES tonemapping** software rasterizer producing RFC 2083 PNGs or multi-angle turnaround contact sheets in tens of milliseconds.
- **Safe Blender CLI Drop-In Compatibility:**
  - Supports `--version`, `--help`, and `-b <scene.blend>` instant SDNA inspection.
  - Transparently performs side-effect-safe pre-run `execv` fallback to upstream Blender (`BLENDER_BLOOD_REAL_BIN` or standard install paths) whenever `-P`/`--python`/`--python-expr`/`-f`/`-a` or unsupported upstream flags are passed. Never re-runs after side effects.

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
```

## CLI Usage

```bash
# Inspect / audit any supported 3D asset or .blend file
blender-blood inspect scene.blend
blender-blood audit model.glb --max-tris 8000

# Convert with transforms
blender-blood convert model.fbx model.glb --scale 0.01 --ground --recompute-normals

# QEM decimation & batch LODs
blender-blood decimate highpoly.glb midpoly.glb --target-tris 4000
blender-blood lod highpoly.glb out/asset --lods 0.5,0.25,0.1 --format glb

# Headless PBR + shadow + SSAO single render & 4-view turnaround sheet
blender-blood render model.glb preview.png --width 512 --height 512 --angle 35 --elevation 20
blender-blood turntable model.glb turnaround.png --width 320 --height 320 --views 4

# Drop-in Blender CLI compatibility
blender-blood -b scene.blend
blender-blood -b scene.blend -P custom_script.py   # transparent pre-run execv fallback
```

### Environment Controls

- `BLENDER_BLOOD_REAL_BIN=/path/to/Blender` — explicit upstream Blender path for pre-run `execv` fallback.
- Prefix arguments with `--allow-upstream` or set `BLENDER_BLOOD_PASSTHROUGH=1` for an explicit bypass. Both require a nonblank `BLOOD_FALLBACK_REASON`. For example, `BLOOD_FALLBACK_REASON="compare renderer output" blender-blood --allow-upstream --version`.
- Automatic pre-run fallback (including Python scripts) needs no configuration. Each handoff appends a UTC timestamp, tool, argument category and count, and supplied or inferred reason to `~/.local/state/blood-usage.jsonl`. Keep reasons free of sensitive information. Logging failures warn on stderr and allow the handoff to proceed.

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
| `src/decimate.blood` | Garland-Heckbert QEM edge-collapse decimator with boundary preservation |
| `src/render.blood` | Pure-Blood PBR + PCF shadow map + SSAO + rim-light rasterizer & RFC 2083 PNG codec |
| `src/cli.blood` | Subcommand handlers & side-effect-safe pre-run dispatch planner |
| `c/sys_shim.c` | Minimal portable C shim for `execv`, CPU count, and executable probe |

## License

MIT — see [LICENSE](LICENSE).
