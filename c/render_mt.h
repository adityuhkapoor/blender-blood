#ifndef BLENDER_BLOOD_RENDER_MT_H
#define BLENDER_BLOOD_RENDER_MT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Packed flat ABI structures shared across CPU (pthreads/Win32), CUDA PTX, Vulkan SPIR-V, and Metal.
//
// BVH node (8 x f32 = 32 bytes):
//   [0..2] min.xyz
//   [3]    left_or_first (int32 bitcast to f32)
//   [4..6] max.xyz
//   [7]    right_or_count (int32 bitcast to f32):
//          if > 0:  leaf node with `first = left_or_first`, `count = right_or_count`
//          if <= 0: internal node with `left = left_or_first`, `right = -right_or_count`
//
// Triangle (24 x f32 = 96 bytes):
//   [0..2]   p0.xyz
//   [3..5]   e1.xyz (p1 - p0)
//   [6..8]   e2.xyz (p2 - p0)
//   [9..11]  n0.xyz
//   [12..14] n1.xyz
//   [15..17] n2.xyz
//   [18..19] uv0.xy
//   [20..21] uv1.xy
//   [22..23] uv2.xy
//
// Material (16 x f32 = 64 bytes):
//   [0..3]   base_color.rgba ([3] = opacity 0..1)
//   [4]      metallic
//   [5]      roughness
//   [6]      coat_weight
//   [7]      coat_roughness
//   [8..10]  emissive.rgb
//   [11]     tex_idx (-1 if untextured; 0..65535 = albedo tex index;
//                     >= 65536 = packed (albedo, roughness):
//                     65536 + ((rough_idx + 1) << 11) + (albedo_idx + 1))
//   [12]     alpha_mode (0 = OPAQUE, 1 = MASK, 2 = BLEND)
//   [13]     alpha_cutoff (default 0.5)
//   [14]     transmission (0..1, KHR_materials_transmission)
//   [15]     ior (default 1.5, KHR_materials_ior)
//
// Texture meta (4 x u32 = 16 bytes per texture):
//   [0]      byte_offset (offset in bytes into concatenated tex_data)
//   [1]      width
//   [2]      height
//   [3]      flags (bit 0 = RGB8 3Bpp instead of RGBA8 4Bpp,
//                   bit 1 = linear data instead of sRGB,
//                   bit 2 = flip V coordinate)
//
// AreaLight (20 x f32 = 80 bytes):
//   [0..2]   pos.xyz
//   [3]      half_w
//   [4..6]   dir.xyz (unit surface normal pointing away from light face)
//   [7]      half_h
//   [8..10]  u.xyz (unit tangent along width)
//   [11]     intensity
//   [12..14] v.xyz (unit tangent along height)
//   [15..17] color.rgb
//   [18]     spot_outer_cos (0 = unrestricted unless spot_inner_cos > 0)
//   [19]     spot_inner_cos (smoothstep cone falloff from outer to inner)
//
// Scene Params (32 x f32 = 128 bytes; legacy 28-float callers zero-padded):
//   [0..2]   eye.xyz
//   [3]      fov_deg
//   [4..6]   target.xyz
//   [7]      exposure
//   [8..10]  up.xyz
//   [11]     env_strength
//   [12]     env_rot_rad
//   [13]     floor_y
//   [14]     floor_roughness
//   [15]     floor_reflect
//   [16]     width (float)
//   [17]     height (float)
//   [18]     samples (float)
//   [19]     bounces (float)
//   [20]     seed (float)
//   [21]     flags (uint32 bitcast to f32):
//            bit 0 = transparent_bg
//            bit 1 = enable_denoise
//            bit 2 = enable_floor
//   [22]     env_w (float)
//   [23]     env_h (float)
//   [24..26] bg_rgb (linear 0..1)
//   [27]     aperture (thin-lens radius in world units; 0 = pinhole)
//   [28]     focus_dist (distance from eye to focal plane; <= 0 = |target - eye|)
//   [29]     cam_roll_rad (camera roll angle around forward axis in radians)
//   [30]     vol_density (homogeneous volumetric spotlight beam density; 0 = off)
//   [31]     reserved

#define BB_PT_NODE_FLOATS 8u
#define BB_PT_TRI_FLOATS 24u
#define BB_PT_MAT_FLOATS 16u
#define BB_PT_LIGHT_FLOATS 20u
#define BB_PT_PARAM_MIN_FLOATS 28u
#define BB_PT_PARAM_FLOATS 32u
#define BB_PT_TEX_META_INTS 4u

#define BB_PT_FLAG_TRANSPARENT 1u
#define BB_PT_FLAG_DENOISE     2u
#define BB_PT_FLAG_FLOOR       4u
#define BB_PT_FLAG_SVGF        8u
#define BB_PT_FLAG_SVGF_RESET  16u

#define BB_TEX_FLAG_RGB8   1u
#define BB_TEX_FLAG_LINEAR 2u
#define BB_TEX_FLAG_FLIP_V 4u

#define BB_BACKEND_AUTO   0
#define BB_BACKEND_CPU    1
#define BB_BACKEND_CUDA   2
#define BB_BACKEND_VULKAN 3
#define BB_BACKEND_METAL  4

typedef void (*bb_row_cb)(uint32_t y0, uint32_t y1, void *ctx);
typedef void (*bb_tile_cb)(
    uint32_t tx, uint32_t ty,
    uint32_t x0, uint32_t y0,
    uint32_t x1, uint32_t y1,
    void *ctx
);

typedef struct {
    const float *nodes;
    size_t node_count;
    const float *tris;
    const int32_t *tri_mats;
    size_t tri_count;
    const float *mats;
    size_t mat_count;
    const float *lights;
    size_t light_count;
    const float *env_rgb;
    uint32_t env_w;
    uint32_t env_h;
    const float *params;
    uint32_t width;
    uint32_t height;
    uint32_t samples;
    uint32_t bounces;
    uint32_t seed;
    uint32_t flags;
    uint8_t *out_rgba;
    const uint8_t *tex_data;
    size_t tex_data_bytes;
    const uint32_t *tex_meta;
    uint32_t tex_count;
} bb_pt_job;

// Portable thread pool / tile scheduler
uint32_t bb_mt_cpu_count(void);
int32_t bb_mt_backend_id(void);
int32_t bb_mt_parallel_for_rows(
    uint32_t total_rows,
    uint32_t chunk_rows,
    uint32_t requested_threads,
    uint64_t cb_fn_addr,
    uint64_t ctx_addr
);
int32_t bb_mt_dispatch_tiles(
    uint32_t width,
    uint32_t height,
    uint32_t tile_size,
    uint32_t requested_threads,
    uint64_t cb_fn_addr,
    uint64_t ctx_addr
);

// C-internal helpers
int32_t bb_mt_run_rows_c(uint32_t total_rows, uint32_t chunk_rows, uint32_t threads, bb_row_cb cb, void *ctx);
int32_t bb_mt_run_tiles_c(uint32_t width, uint32_t height, uint32_t tile_size, uint32_t threads, bb_tile_cb cb, void *ctx);

// Multi-threaded CPU BVH path-tracer kernel
int32_t bb_cpu_trace_pt(const bb_pt_job *job, uint32_t requested_threads);

// Trace a pre-built flat BVH with the selected backend (untextured).
int32_t bb_backend_trace_pt(
    const float *nodes, size_t nodes_len,
    const float *tris, size_t tris_len,
    const int32_t *tri_mats, size_t tri_mats_len,
    const float *mats, size_t mats_len,
    const float *lights, size_t lights_len,
    const float *env_rgb, size_t env_len,
    const float *params, size_t params_len,
    int32_t backend_req,
    uint32_t requested_threads,
    uint8_t *out_rgba, size_t out_len
);

// Trace a pre-built flat BVH with packed UV albedo / optional roughness textures.
// tex_meta layout: [byte_offset, width, height, flags] per texture (4 u32s each).
int32_t bb_backend_trace_pt_tex(
    const float *nodes, size_t nodes_len,
    const float *tris, size_t tris_len,
    const int32_t *tri_mats, size_t tri_mats_len,
    const float *mats, size_t mats_len,
    const float *lights, size_t lights_len,
    const float *env_rgb, size_t env_len,
    const uint8_t *tex_data, size_t tex_data_len,
    const uint32_t *tex_meta, size_t tex_meta_len,
    const float *params, size_t params_len,
    int32_t backend_req,
    uint32_t requested_threads,
    uint8_t *out_rgba, size_t out_len
);

// Fast C 8-bin SAH BVH builder over packed flat triangles (24 f32 / tri).
// Does not mutate tris_f32; outputs leaf-grouped permutation in out_tri_order[0..tri_count-1].
// Returns 0 on success, -1 on invalid args, -2 on OOM, -3 if max_nodes is insufficient.
int32_t bb_build_bvh_flat(
    const float *tris_f32,
    uint32_t tri_count,
    float *out_nodes_f32,
    uint32_t max_nodes,
    uint32_t *out_node_count,
    uint32_t *out_tri_order
);

// Blood slice-ABI wrapper for bb_build_bvh_flat.
int32_t bb_build_bvh_flat_slice(
    const float *tris_f32, size_t tris_len,
    uint32_t tri_count,
    float *out_nodes_f32, size_t out_nodes_len,
    uint32_t max_nodes,
    uint32_t *out_node_count, size_t out_node_count_len,
    uint32_t *out_tri_order, size_t out_tri_order_len
);

// High-level helper: build BVH on CPU from raw mesh triangles and run path tracer.
// Used directly by multi-core benchmark and optional CLI fast path.
int32_t bb_backend_render_mesh_pt(
    const float *positions, size_t pos_len,
    const float *normals, size_t nrm_len,
    const uint32_t *indices, size_t idx_len,
    const int32_t *tri_mats, size_t tri_mats_len,
    const float *mats, size_t mats_len,
    const float *params, size_t params_len,
    int32_t backend_req,
    uint32_t requested_threads,
    uint8_t *out_rgba, size_t out_len
);

// GPU backend probe/dispatch hooks (c/gpu_backend.c & c/metal_backend.m)
typedef struct {
    int32_t available;
    int32_t kernel_ready;
    int32_t unified_memory;
    int32_t raytracing_hw;
    uint64_t working_set_mb;
    uint64_t max_buffer_mb;
    char name[256];
} bb_metal_info;

#if defined(__APPLE__)
int32_t bb_metal_probe(bb_metal_info *out_info);
int32_t bb_metal_render_pt(const bb_pt_job *job);
int32_t bb_metal_render_pt_tex(
    const bb_pt_job *job,
    const uint8_t *tex_data,
    size_t tex_data_bytes,
    const uint32_t *tex_meta,
    uint32_t tex_count
);
uint64_t bb_metal_tex_cache_hits(void);
int32_t bb_metal_hwrt_enabled(void);
uint64_t bb_metal_blas_cache_hits(void);
uint64_t bb_metal_blas_builds(void);
void bb_metal_set_hwrt_override(int32_t mode);
void bb_metal_svgf_reset(void);
#endif

void bb_cpu_svgf_reset(void);
void bb_svgf_reset_history(void);

int32_t bb_gpu_cuda_available(void);
int32_t bb_gpu_vulkan_available(void);
int32_t bb_gpu_metal_available(void);
int32_t bb_gpu_metal_hwrt_enabled(void);
uint64_t bb_gpu_metal_blas_cache_hits(void);
uint64_t bb_gpu_metal_blas_builds(void);
void bb_gpu_metal_set_hwrt_override(int32_t mode);
int32_t bb_gpu_active_backend_id(int32_t backend_req);
uint64_t bb_gpu_metal_tex_cache_hits(void);
int32_t bb_gpu_dispatch_pt(const bb_pt_job *job, int32_t backend_req);
int32_t bb_gpu_dispatch_pt_tex(
    const bb_pt_job *job,
    const uint8_t *tex_data,
    size_t tex_data_bytes,
    const uint32_t *tex_meta,
    uint32_t tex_count,
    int32_t backend_req
);
int32_t bb_gpu_probe_json(uint8_t *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif // BLENDER_BLOOD_RENDER_MT_H
