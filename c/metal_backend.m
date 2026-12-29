// Native Apple Silicon Metal GPU compute backend for blender-blood.
// Compiled exclusively on macOS with ARC (-fobjc-arc) and linked against
// Metal.framework and Foundation.framework. Zero external shader files are
// required at runtime: the MSL source is embedded from c/kernels/pt_bvh_metal_src.h.
//
// Features:
// - Runtime Metal Hardware Ray Tracing (MTLPrimitiveAccelerationStructure BLAS +
//   single-instance MTLInstanceAccelerationStructure TLAS) with cached FNV-1a
//   geometry hash reuse and automatic software BVH fallback (or BLENDER_BLOOD_HWRT=0).
// - SVGF temporal denoiser (primary-hit albedo/normal/depth/world_pos AOVs,
//   reprojection with normal/depth/albedo disocclusion rejection, EMA alpha=0.2,
//   clamped variance moments, and 3-iteration edge-preserving A-Trous wavelet).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "render_mt.h"
#include "kernels/pt_bvh_metal_src.h"

typedef struct {
    uint32_t node_count;
    uint32_t tri_count;
    uint32_t mat_count;
    uint32_t light_count;
    uint32_t width;
    uint32_t height;
    uint32_t samples;
    uint32_t bounces;
    uint32_t seed;
    uint32_t flags;
    uint32_t env_w;
    uint32_t env_h;
    uint32_t tex_count;
    uint32_t tex_data_bytes;
    uint32_t pad1;
    uint32_t pad2;
} bb_metal_uniforms;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t reset;
    uint32_t step;
    float prev_vp_r0[4];
    float prev_vp_r1[4];
    float prev_vp_r2[4];
    float prev_eye_fov[4];
    float cur_eye_fov[4];
    float prev_fwd[4];
    float cur_fwd[4];
    float alpha_min;
    float depth_thresh;
    float normal_thresh;
    float pad0;
} bb_metal_svgf_uniforms;

typedef struct {
    float eye[3];
    float fov_deg;
    float fwd[3];
    float vp_r0[4];
    float vp_r1[4];
    float vp_r2[4];
} bb_svgf_cam_state;

typedef struct {
    pthread_mutex_t mu;
    int probed;
    int available;
    int kernel_ready;
    int unified_memory;
    int raytracing_hw;
    int hwrt_compiled;
    int hwrt_override; // -1 = auto/env, 0 = force SW BVH, 1 = force HW RT
    uint64_t working_set_mb;
    uint64_t max_buffer_mb;
    char name[256];

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_trace;
    id<MTLComputePipelineState> pso_trace_hwrt;
    id<MTLComputePipelineState> pso_tonemap;
    id<MTLComputePipelineState> pso_svgf_temporal;
    id<MTLComputePipelineState> pso_svgf_atrous;
    id<MTLComputePipelineState> pso_svgf_tonemap;

    // Reusable shared-memory buffers (zero-copy on Apple Silicon unified memory).
    id<MTLBuffer> buf_nodes;
    size_t cap_nodes;
    id<MTLBuffer> buf_tris;
    size_t cap_tris;
    id<MTLBuffer> buf_tri_mats;
    size_t cap_tri_mats;
    id<MTLBuffer> buf_mats;
    size_t cap_mats;
    id<MTLBuffer> buf_lights;
    size_t cap_lights;
    id<MTLBuffer> buf_env;
    size_t cap_env;
    id<MTLBuffer> buf_params;
    size_t cap_params;
    id<MTLBuffer> buf_tex_data;
    size_t cap_tex_data;
    id<MTLBuffer> buf_tex_meta;
    size_t cap_tex_meta;
    id<MTLBuffer> buf_hdr;
    size_t cap_hdr;
    id<MTLBuffer> buf_out;
    size_t cap_out;

    // SVGF AOV & temporal history buffers.
    id<MTLBuffer> buf_aov_albedo;
    size_t cap_aov_albedo;
    id<MTLBuffer> buf_aov_normal;
    size_t cap_aov_normal;
    id<MTLBuffer> buf_aov_world_pos;
    size_t cap_aov_world_pos;
    id<MTLBuffer> buf_svgf_prev_hdr;
    size_t cap_svgf_prev_hdr;
    id<MTLBuffer> buf_svgf_prev_moments;
    size_t cap_svgf_prev_moments;
    id<MTLBuffer> buf_svgf_prev_albedo;
    size_t cap_svgf_prev_albedo;
    id<MTLBuffer> buf_svgf_prev_normal;
    size_t cap_svgf_prev_normal;
    id<MTLBuffer> buf_svgf_accum_hdr;
    size_t cap_svgf_accum_hdr;
    id<MTLBuffer> buf_svgf_accum_moments;
    size_t cap_svgf_accum_moments;
    id<MTLBuffer> buf_svgf_ping;
    size_t cap_svgf_ping;
    id<MTLBuffer> buf_svgf_pong;
    size_t cap_svgf_pong;

    int svgf_prev_valid;
    uint32_t svgf_prev_w;
    uint32_t svgf_prev_h;
    bb_svgf_cam_state svgf_prev_cam;

    // Hardware ray tracing acceleration structure caches (keyed by tris FNV-1a hash).
    id<MTLBuffer> buf_rt_verts;
    size_t cap_rt_verts;
    id<MTLBuffer> buf_rt_instances;
    size_t cap_rt_instances;
    id<MTLBuffer> buf_rt_scratch;
    size_t cap_rt_scratch;
    id<MTLAccelerationStructure> blas API_AVAILABLE(macos(11.0));
    id<MTLAccelerationStructure> tlas API_AVAILABLE(macos(11.0));
    int cached_blas_valid;
    uint64_t cached_blas_hash;
    size_t cached_blas_tri_count;
    uint64_t blas_cache_hits;
    uint64_t blas_builds;

    // Persistent static-buffer caches (avoids re-copying unchanged BVH/mesh/mat/env buffers per frame).
    int cached_nodes_valid;
    uint64_t cached_nodes_hash;
    size_t cached_nodes_bytes;
    int cached_tris_valid;
    uint64_t cached_tris_hash;
    size_t cached_tris_bytes;
    int cached_tri_mats_valid;
    uint64_t cached_tri_mats_hash;
    size_t cached_tri_mats_bytes;
    int cached_mats_valid;
    uint64_t cached_mats_hash;
    size_t cached_mats_bytes;
    int cached_env_valid;
    uint64_t cached_env_hash;
    size_t cached_env_bytes;

    // Persistent texture atlas cache (avoids re-copying multi-MB textures each frame).
    int cached_tex_valid;
    uint64_t cached_tex_hash;
    uint64_t cached_tex_meta_hash;
    size_t cached_tex_data_bytes;
    uint32_t cached_tex_count;
    uint64_t tex_cache_hits;
} bb_metal_state;

static bb_metal_state g_metal = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .probed = 0,
    .hwrt_override = -1,
};

static id<MTLBuffer> bb_metal_ensure_buf(
    id<MTLDevice> dev,
    id<MTLBuffer> __strong *slot,
    size_t *cap,
    size_t needed
) {
    size_t req = needed < 64u ? 64u : needed;
    if (*slot != nil && *cap >= req) {
        return *slot;
    }
    size_t alloc_sz = req;
    if (*cap > 0u && alloc_sz < (*cap * 2u)) {
        size_t doubled = *cap * 2u;
        if (doubled <= (size_t)dev.maxBufferLength) {
            alloc_sz = doubled;
        }
    }
    if (alloc_sz > (size_t)dev.maxBufferLength) {
        return nil;
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!buf) {
        return nil;
    }
    *slot = buf;
    *cap = alloc_sz;
    return buf;
}

static void bb_swap_buf_pair(
    id<MTLBuffer> __strong *a, size_t *cap_a,
    id<MTLBuffer> __strong *b, size_t *cap_b
) {
    id<MTLBuffer> tmp = *a;
    size_t tmp_cap = *cap_a;
    *a = *b;
    *cap_a = *cap_b;
    *b = tmp;
    *cap_b = tmp_cap;
}

static void bb_metal_init_locked(void) {
    if (g_metal.probed) {
        return;
    }
    g_metal.probed = 1;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return;
        }

        g_metal.device = dev;
        NSString *dev_name = dev.name ?: @"Apple GPU";
        const char *utf8 = [dev_name UTF8String];
        if (utf8) {
            strncpy(g_metal.name, utf8, sizeof(g_metal.name) - 1u);
            g_metal.name[sizeof(g_metal.name) - 1u] = '\0';
        }
        g_metal.unified_memory = dev.hasUnifiedMemory ? 1 : 0;
        g_metal.working_set_mb = (uint64_t)(dev.recommendedMaxWorkingSetSize / (1024ULL * 1024ULL));
        g_metal.max_buffer_mb = (uint64_t)(dev.maxBufferLength / (1024ULL * 1024ULL));
        if (@available(macOS 11.0, *)) {
            g_metal.raytracing_hw = dev.supportsRaytracing ? 1 : 0;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            g_metal.device = nil;
            return;
        }
        g_metal.queue = queue;

        NSString *src = [[NSString alloc] initWithBytes:bb_pt_bvh_metal_src
                                                 length:(NSUInteger)bb_pt_bvh_metal_src_len
                                               encoding:NSUTF8StringEncoding];
        if (!src) {
            g_metal.queue = nil;
            g_metal.device = nil;
            return;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = nil;
        if (g_metal.raytracing_hw) {
            if (@available(macOS 11.0, *)) {
                MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
                opts.preprocessorMacros = @{ @"BB_ENABLE_HWRT": @1 };
                if (@available(macOS 12.0, *)) {
                    opts.languageVersion = MTLLanguageVersion2_4;
                } else {
                    opts.languageVersion = MTLLanguageVersion2_3;
                }
                lib = [dev newLibraryWithSource:src options:opts error:&err];
                if (lib && !err) {
                    g_metal.hwrt_compiled = 1;
                } else {
                    lib = nil;
                    err = nil;
                }
            }
        }
        if (!lib) {
            lib = [dev newLibraryWithSource:src options:nil error:&err];
        }
        if (!lib || err) {
            g_metal.queue = nil;
            g_metal.device = nil;
            return;
        }

        id<MTLFunction> fn_trace = [lib newFunctionWithName:@"bb_pt_bvh_kernel"];
        id<MTLFunction> fn_tonemap = [lib newFunctionWithName:@"bb_pt_denoise_tonemap_kernel"];
        id<MTLFunction> fn_svgf_temp = [lib newFunctionWithName:@"bb_svgf_temporal_kernel"];
        id<MTLFunction> fn_svgf_atrous = [lib newFunctionWithName:@"bb_svgf_atrous_kernel"];
        id<MTLFunction> fn_svgf_tm = [lib newFunctionWithName:@"bb_svgf_tonemap_kernel"];
        if (!fn_trace || !fn_tonemap) {
            g_metal.queue = nil;
            g_metal.device = nil;
            return;
        }

        id<MTLComputePipelineState> pso_trace = [dev newComputePipelineStateWithFunction:fn_trace error:&err];
        if (!pso_trace || err) {
            g_metal.queue = nil;
            g_metal.device = nil;
            return;
        }

        id<MTLComputePipelineState> pso_tonemap = [dev newComputePipelineStateWithFunction:fn_tonemap error:&err];
        if (!pso_tonemap || err) {
            g_metal.queue = nil;
            g_metal.device = nil;
            return;
        }

        g_metal.pso_trace = pso_trace;
        g_metal.pso_tonemap = pso_tonemap;

        if (fn_svgf_temp && fn_svgf_atrous && fn_svgf_tm) {
            id<MTLComputePipelineState> pso_st = [dev newComputePipelineStateWithFunction:fn_svgf_temp error:&err];
            id<MTLComputePipelineState> pso_sa = (!err && pso_st) ? [dev newComputePipelineStateWithFunction:fn_svgf_atrous error:&err] : nil;
            id<MTLComputePipelineState> pso_stm = (!err && pso_sa) ? [dev newComputePipelineStateWithFunction:fn_svgf_tm error:&err] : nil;
            if (pso_st && pso_sa && pso_stm && !err) {
                g_metal.pso_svgf_temporal = pso_st;
                g_metal.pso_svgf_atrous = pso_sa;
                g_metal.pso_svgf_tonemap = pso_stm;
            }
            err = nil;
        }

        if (g_metal.hwrt_compiled) {
            id<MTLFunction> fn_hw = [lib newFunctionWithName:@"bb_pt_bvh_hwrt_kernel"];
            if (fn_hw) {
                id<MTLComputePipelineState> pso_hw = [dev newComputePipelineStateWithFunction:fn_hw error:&err];
                if (pso_hw && !err) {
                    g_metal.pso_trace_hwrt = pso_hw;
                } else {
                    g_metal.hwrt_compiled = 0;
                }
            } else {
                g_metal.hwrt_compiled = 0;
            }
        }

        g_metal.kernel_ready = 1;
        g_metal.available = 1;
    }
}

static int bb_env_is_disabled(const char *name) {
    const char *v = getenv(name);
    if (!v || v[0] == '\0') return 0;
    if (strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 ||
        strcasecmp(v, "off") == 0 || strcasecmp(v, "no") == 0) {
        return 1;
    }
    return 0;
}

static int bb_metal_should_use_hwrt_locked(size_t tri_count) {
    if (!g_metal.raytracing_hw || !g_metal.hwrt_compiled || !g_metal.pso_trace_hwrt) {
        return 0;
    }
    if (tri_count == 0u) {
        return 0;
    }
    if (g_metal.hwrt_override == 0) return 0;
    if (g_metal.hwrt_override == 1) return 1;
    if (bb_env_is_disabled("BLENDER_BLOOD_HWRT")) return 0;
    return 1;
}

int32_t bb_metal_probe(bb_metal_info *out_info) {
    pthread_mutex_lock(&g_metal.mu);
    bb_metal_init_locked();
    int32_t avail = g_metal.available ? 1 : 0;
    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        out_info->available = avail;
        out_info->kernel_ready = g_metal.kernel_ready ? 1 : 0;
        out_info->unified_memory = g_metal.unified_memory ? 1 : 0;
        out_info->raytracing_hw = g_metal.raytracing_hw ? 1 : 0;
        out_info->working_set_mb = g_metal.working_set_mb;
        out_info->max_buffer_mb = g_metal.max_buffer_mb;
        strncpy(out_info->name, g_metal.name, sizeof(out_info->name) - 1u);
        out_info->name[sizeof(out_info->name) - 1u] = '\0';
    }
    pthread_mutex_unlock(&g_metal.mu);
    return avail;
}

int32_t bb_metal_hwrt_enabled(void) {
    pthread_mutex_lock(&g_metal.mu);
    bb_metal_init_locked();
    int32_t en = (g_metal.raytracing_hw && g_metal.hwrt_compiled && g_metal.pso_trace_hwrt != nil &&
                  g_metal.hwrt_override != 0 &&
                  (g_metal.hwrt_override == 1 || !bb_env_is_disabled("BLENDER_BLOOD_HWRT"))) ? 1 : 0;
    pthread_mutex_unlock(&g_metal.mu);
    return en;
}

uint64_t bb_metal_blas_cache_hits(void) {
    pthread_mutex_lock(&g_metal.mu);
    uint64_t hits = g_metal.blas_cache_hits;
    pthread_mutex_unlock(&g_metal.mu);
    return hits;
}

uint64_t bb_metal_blas_builds(void) {
    pthread_mutex_lock(&g_metal.mu);
    uint64_t builds = g_metal.blas_builds;
    pthread_mutex_unlock(&g_metal.mu);
    return builds;
}

void bb_metal_set_hwrt_override(int32_t mode) {
    pthread_mutex_lock(&g_metal.mu);
    if (mode < 0) g_metal.hwrt_override = -1;
    else if (mode == 0) g_metal.hwrt_override = 0;
    else g_metal.hwrt_override = 1;
    pthread_mutex_unlock(&g_metal.mu);
}

void bb_metal_svgf_reset(void) {
    pthread_mutex_lock(&g_metal.mu);
    g_metal.svgf_prev_valid = 0;
    g_metal.svgf_prev_w = 0u;
    g_metal.svgf_prev_h = 0u;
    pthread_mutex_unlock(&g_metal.mu);
}

static uint64_t bb_fnv1a_bytes(const void *ptr, size_t n, uint64_t h) {
    const uint8_t *p = (const uint8_t *)ptr;
    for (size_t i = 0u; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t bb_fnv1a_u64_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static uint64_t bb_hash_bytes(const void *ptr, size_t bytes) {
    uint64_t h = 14695981039346656037ULL;
    h = bb_fnv1a_u64_mix(h, (uint64_t)bytes);
    if (!ptr || bytes == 0u) {
        return h;
    }
    const uint8_t *data = (const uint8_t *)ptr;
    if (bytes <= 262144u) {
        size_t words = bytes / 8u;
        for (size_t i = 0u; i < words; ++i) {
            uint64_t w = 0u;
            memcpy(&w, data + i * 8u, 8u);
            h = bb_fnv1a_u64_mix(h, w);
        }
        size_t rem = bytes & 7u;
        if (rem > 0u) {
            h = bb_fnv1a_bytes(data + words * 8u, rem, h);
        }
        return h;
    }
    const size_t chunk = 65536u;
    const size_t mid = (bytes - chunk) / 2u;
    const size_t tail = bytes - chunk;
    const size_t offsets[3] = { 0u, mid, tail };
    for (int k = 0; k < 3; ++k) {
        const uint8_t *base = data + offsets[k];
        for (size_t i = 0u; i < chunk; i += 8u) {
            uint64_t w = 0u;
            memcpy(&w, base + i, 8u);
            h = bb_fnv1a_u64_mix(h, w);
        }
    }
    size_t step = (bytes - 8u) / 1024u;
    if (step < 8u) step = 8u;
    for (size_t pos = 0u; pos + 8u <= bytes; pos += step) {
        uint64_t w = 0u;
        memcpy(&w, data + pos, 8u);
        h = bb_fnv1a_u64_mix(h, w);
    }
    return h;
}

uint64_t bb_metal_tex_cache_hits(void) {
    pthread_mutex_lock(&g_metal.mu);
    uint64_t hits = g_metal.tex_cache_hits;
    pthread_mutex_unlock(&g_metal.mu);
    return hits;
}

static int32_t bb_metal_upload(
    id<MTLDevice> dev,
    id<MTLBuffer> __strong *slot,
    size_t *cap,
    const void *src,
    size_t bytes
) {
    id<MTLBuffer> buf = bb_metal_ensure_buf(dev, slot, cap, bytes);
    if (!buf) {
        return -1;
    }
    if (src && bytes > 0u) {
        memcpy(buf.contents, src, bytes);
    } else {
        memset(buf.contents, 0, bytes < 64u ? bytes : 64u);
    }
    return 0;
}

static int32_t bb_metal_upload_cached(
    id<MTLDevice> dev,
    id<MTLBuffer> __strong *slot,
    size_t *cap,
    int *valid,
    uint64_t *cached_hash,
    size_t *cached_bytes,
    const void *src,
    size_t bytes
) {
    if (!src || bytes == 0u) {
        if (*slot != nil && *valid && *cached_bytes == 0u) {
            return 0;
        }
        if (bb_metal_upload(dev, slot, cap, NULL, 64u) != 0) {
            return -1;
        }
        *valid = 1;
        *cached_hash = 0u;
        *cached_bytes = 0u;
        return 0;
    }
    uint64_t h = bb_hash_bytes(src, bytes);
    if (*slot != nil && *valid && *cached_bytes == bytes && *cached_hash == h) {
        return 0;
    }
    if (bb_metal_upload(dev, slot, cap, src, bytes) != 0) {
        return -1;
    }
    *valid = 1;
    *cached_hash = h;
    *cached_bytes = bytes;
    return 0;
}

static void bb_svgf_build_cam(const float *params, uint32_t w, uint32_t h, bb_svgf_cam_state *out) {
    float ex = params[0], ey = params[1], ez = params[2];
    float fov_deg = params[3] > 1.0f ? params[3] : 38.0f;
    float tx = params[4], ty = params[5], tz = params[6];
    float ux = params[8], uy = params[9], uz = params[10];
    if (ux * ux + uy * uy + uz * uz < 1.0e-6f) { ux = 0.0f; uy = 1.0f; uz = 0.0f; }

    float fx = tx - ex, fy = ty - ey, fz = tz - ez;
    float fl = sqrtf(fx * fx + fy * fy + fz * fz);
    if (fl <= 1.0e-6f) { fx = 0.0f; fy = 0.0f; fz = -1.0f; }
    else { float inv = 1.0f / fl; fx *= inv; fy *= inv; fz *= inv; }

    float rx = fy * uz - fz * uy;
    float ry = fz * ux - fx * uz;
    float rz = fx * uy - fy * ux;
    float rl = sqrtf(rx * rx + ry * ry + rz * rz);
    if (rl <= 1.0e-6f) { rx = 1.0f; ry = 0.0f; rz = 0.0f; }
    else { float inv = 1.0f / rl; rx *= inv; ry *= inv; rz *= inv; }

    float cx = ry * fz - rz * fy;
    float cy = rz * fx - rx * fz;
    float cz = rx * fy - ry * fx;

    float roll = params[29];
    if (fabsf(roll) > 1.0e-6f) {
        float cr = cosf(roll), sr = sinf(roll);
        float r0x = rx, r0y = ry, r0z = rz;
        float u0x = cx, u0y = cy, u0z = cz;
        rx = r0x * cr + u0x * sr; ry = r0y * cr + u0y * sr; rz = r0z * cr + u0z * sr;
        cx = u0x * cr - r0x * sr; cy = u0y * cr - r0y * sr; cz = u0z * cr - r0z * sr;
    }

    float tan_half_fov = tanf(fov_deg * 3.14159265358979323846f / 360.0f);
    float aspect = (h > 0u) ? ((float)w / (float)h) : 1.0f;
    float inv_x = 1.0f / fmaxf(aspect * tan_half_fov, 1.0e-5f);
    float inv_y = 1.0f / fmaxf(tan_half_fov, 1.0e-5f);

    memset(out, 0, sizeof(*out));
    out->eye[0] = ex; out->eye[1] = ey; out->eye[2] = ez;
    out->fov_deg = fov_deg;
    out->fwd[0] = fx; out->fwd[1] = fy; out->fwd[2] = fz;
    out->vp_r0[0] = rx * inv_x; out->vp_r0[1] = ry * inv_x; out->vp_r0[2] = rz * inv_x;
    out->vp_r0[3] = -(rx * ex + ry * ey + rz * ez) * inv_x;
    out->vp_r1[0] = cx * inv_y; out->vp_r1[1] = cy * inv_y; out->vp_r1[2] = cz * inv_y;
    out->vp_r1[3] = -(cx * ex + cy * ey + cz * ez) * inv_y;
    out->vp_r2[0] = fx; out->vp_r2[1] = fy; out->vp_r2[2] = fz;
    out->vp_r2[3] = -(fx * ex + fy * ey + fz * ez);
}

static int bb_svgf_is_teleport(const bb_svgf_cam_state *prev, const bb_svgf_cam_state *cur) {
    float dx = cur->eye[0] - prev->eye[0];
    float dy = cur->eye[1] - prev->eye[1];
    float dz = cur->eye[2] - prev->eye[2];
    if (dx * dx + dy * dy + dz * dz > 25.0f) return 1;
    float dot_f = cur->fwd[0] * prev->fwd[0] + cur->fwd[1] * prev->fwd[1] + cur->fwd[2] * prev->fwd[2];
    if (dot_f < 0.5f) return 1;
    if (fabsf(cur->fov_deg - prev->fov_deg) > 15.0f) return 1;
    return 0;
}

// Build (or reuse from FNV-1a geometry hash cache) BLAS + 1-instance TLAS into `cmd`.
// Returns: 0 = cache hit (reused), 1 = built into `cmd`, -1 = error (caller falls back to SW BVH).
API_AVAILABLE(macos(11.0))
static int bb_metal_prepare_accel_locked(
    id<MTLDevice> dev,
    id<MTLCommandBuffer> cmd,
    const bb_pt_job *job,
    uint64_t tris_hash
) {
    if (!job || !job->tris || job->tri_count == 0u) {
        return -1;
    }
    if (g_metal.cached_blas_valid && g_metal.blas != nil && g_metal.tlas != nil &&
        g_metal.cached_blas_hash == tris_hash && g_metal.cached_blas_tri_count == job->tri_count) {
        g_metal.blas_cache_hits++;
        return 0;
    }

    size_t verts_bytes = job->tri_count * 9u * sizeof(float);
    id<MTLBuffer> vbuf = bb_metal_ensure_buf(dev, &g_metal.buf_rt_verts, &g_metal.cap_rt_verts, verts_bytes);
    id<MTLBuffer> ibuf = bb_metal_ensure_buf(dev, &g_metal.buf_rt_instances, &g_metal.cap_rt_instances,
                                             sizeof(MTLAccelerationStructureInstanceDescriptor));
    if (!vbuf || !ibuf) {
        return -1;
    }

    float *dst = (float *)vbuf.contents;
    const float *src = job->tris;
    for (size_t i = 0u; i < job->tri_count; ++i) {
        const float *t = src + i * BB_PT_TRI_FLOATS;
        float p0x = t[0], p0y = t[1], p0z = t[2];
        float *o = dst + i * 9u;
        o[0] = p0x;        o[1] = p0y;        o[2] = p0z;
        o[3] = p0x + t[3]; o[4] = p0y + t[4]; o[5] = p0z + t[5];
        o[6] = p0x + t[6]; o[7] = p0y + t[7]; o[8] = p0z + t[8];
    }

    MTLAccelerationStructureTriangleGeometryDescriptor *geom = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geom.vertexBuffer = vbuf;
    geom.vertexStride = 3u * sizeof(float);
    geom.triangleCount = (NSUInteger)job->tri_count;
    geom.opaque = YES;

    MTLPrimitiveAccelerationStructureDescriptor *prim_desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    prim_desc.geometryDescriptors = @[geom];

    MTLAccelerationStructureSizes blas_sizes = [dev accelerationStructureSizesWithDescriptor:prim_desc];
    id<MTLAccelerationStructure> blas = [dev newAccelerationStructureWithSize:blas_sizes.accelerationStructureSize];
    if (!blas) {
        return -1;
    }

    MTLAccelerationStructureInstanceDescriptor inst;
    memset(&inst, 0, sizeof(inst));
    inst.transformationMatrix.columns[0] = MTLPackedFloat3Make(1.0f, 0.0f, 0.0f);
    inst.transformationMatrix.columns[1] = MTLPackedFloat3Make(0.0f, 1.0f, 0.0f);
    inst.transformationMatrix.columns[2] = MTLPackedFloat3Make(0.0f, 0.0f, 1.0f);
    inst.transformationMatrix.columns[3] = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
    inst.options = MTLAccelerationStructureInstanceOptionOpaque;
    inst.mask = 0xFFu;
    inst.intersectionFunctionTableOffset = 0u;
    inst.accelerationStructureIndex = 0u;
    memcpy(ibuf.contents, &inst, sizeof(inst));

    MTLInstanceAccelerationStructureDescriptor *inst_desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    inst_desc.instancedAccelerationStructures = @[blas];
    inst_desc.instanceCount = 1u;
    inst_desc.instanceDescriptorBuffer = ibuf;

    MTLAccelerationStructureSizes tlas_sizes = [dev accelerationStructureSizesWithDescriptor:inst_desc];
    id<MTLAccelerationStructure> tlas = [dev newAccelerationStructureWithSize:tlas_sizes.accelerationStructureSize];
    if (!tlas) {
        return -1;
    }

    size_t scratch_sz = blas_sizes.buildScratchBufferSize > tlas_sizes.buildScratchBufferSize
        ? (size_t)blas_sizes.buildScratchBufferSize
        : (size_t)tlas_sizes.buildScratchBufferSize;
    id<MTLBuffer> sbuf = bb_metal_ensure_buf(dev, &g_metal.buf_rt_scratch, &g_metal.cap_rt_scratch, scratch_sz);
    if (!sbuf) {
        return -1;
    }

    id<MTLAccelerationStructureCommandEncoder> aenc1 = [cmd accelerationStructureCommandEncoder];
    if (!aenc1) {
        return -1;
    }
    [aenc1 buildAccelerationStructure:blas descriptor:prim_desc scratchBuffer:sbuf scratchBufferOffset:0u];
    [aenc1 endEncoding];

    id<MTLAccelerationStructureCommandEncoder> aenc2 = [cmd accelerationStructureCommandEncoder];
    if (!aenc2) {
        return -1;
    }
    [aenc2 buildAccelerationStructure:tlas descriptor:inst_desc scratchBuffer:sbuf scratchBufferOffset:0u];
    [aenc2 endEncoding];

    g_metal.blas = blas;
    g_metal.tlas = tlas;
    g_metal.cached_blas_valid = 0; // flipped to 1 only after command buffer completes
    g_metal.cached_blas_hash = tris_hash;
    g_metal.cached_blas_tri_count = job->tri_count;
    g_metal.blas_builds++;
    return 1;
}

int32_t bb_metal_render_pt_tex(
    const bb_pt_job *job,
    const uint8_t *tex_data,
    size_t tex_data_bytes,
    const uint32_t *tex_meta,
    uint32_t tex_count
) {
    if (!job || !job->params || !job->out_rgba || job->width == 0u || job->height == 0u) {
        return -1;
    }

    int32_t rc = -1;
    pthread_mutex_lock(&g_metal.mu);
    bb_metal_init_locked();
    if (!g_metal.available || !g_metal.pso_trace || !g_metal.pso_tonemap) {
        pthread_mutex_unlock(&g_metal.mu);
        return -1;
    }

    @autoreleasepool {
        id<MTLDevice> dev = g_metal.device;

        size_t nodes_bytes = job->node_count > 0u ? job->node_count * BB_PT_NODE_FLOATS * sizeof(float) : 64u;
        size_t tris_bytes = job->tri_count > 0u ? job->tri_count * BB_PT_TRI_FLOATS * sizeof(float) : 96u;
        size_t tm_bytes = job->tri_count > 0u ? job->tri_count * sizeof(int32_t) : 64u;
        size_t mats_bytes = job->mat_count > 0u ? job->mat_count * BB_PT_MAT_FLOATS * sizeof(float) : 64u;
        size_t lights_bytes = job->light_count > 0u ? job->light_count * BB_PT_LIGHT_FLOATS * sizeof(float) : 80u;
        size_t env_bytes = (job->env_rgb && job->env_w > 0u && job->env_h > 0u)
            ? (size_t)job->env_w * (size_t)job->env_h * 3u * sizeof(float)
            : 64u;
        size_t params_bytes = BB_PT_PARAM_FLOATS * sizeof(float);
        size_t tdata_bytes = (tex_data && tex_data_bytes > 0u) ? tex_data_bytes : 64u;
        size_t tmeta_bytes = (tex_meta && tex_count > 0u) ? (size_t)tex_count * 4u * sizeof(uint32_t) : 64u;
        size_t npx = (size_t)job->width * (size_t)job->height;
        size_t hdr_bytes = npx * 4u * sizeof(float);
        size_t out_bytes = npx * 4u;

        if (bb_metal_upload_cached(dev, &g_metal.buf_nodes, &g_metal.cap_nodes,
                                   &g_metal.cached_nodes_valid, &g_metal.cached_nodes_hash, &g_metal.cached_nodes_bytes,
                                   (job->node_count > 0u ? job->nodes : NULL),
                                   (job->node_count > 0u ? nodes_bytes : 0u)) != 0) goto done;
        if (bb_metal_upload_cached(dev, &g_metal.buf_tris, &g_metal.cap_tris,
                                   &g_metal.cached_tris_valid, &g_metal.cached_tris_hash, &g_metal.cached_tris_bytes,
                                   (job->tri_count > 0u ? job->tris : NULL),
                                   (job->tri_count > 0u ? tris_bytes : 0u)) != 0) goto done;
        if (bb_metal_upload_cached(dev, &g_metal.buf_tri_mats, &g_metal.cap_tri_mats,
                                   &g_metal.cached_tri_mats_valid, &g_metal.cached_tri_mats_hash, &g_metal.cached_tri_mats_bytes,
                                   (job->tri_count > 0u ? job->tri_mats : NULL),
                                   (job->tri_count > 0u ? tm_bytes : 0u)) != 0) goto done;
        if (bb_metal_upload_cached(dev, &g_metal.buf_mats, &g_metal.cap_mats,
                                   &g_metal.cached_mats_valid, &g_metal.cached_mats_hash, &g_metal.cached_mats_bytes,
                                   (job->mat_count > 0u ? job->mats : NULL),
                                   (job->mat_count > 0u ? mats_bytes : 0u)) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_lights, &g_metal.cap_lights,
                            (job->light_count > 0u ? job->lights : NULL), lights_bytes) != 0) goto done;
        if (bb_metal_upload_cached(dev, &g_metal.buf_env, &g_metal.cap_env,
                                   &g_metal.cached_env_valid, &g_metal.cached_env_hash, &g_metal.cached_env_bytes,
                                   ((job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? job->env_rgb : NULL),
                                   ((job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? env_bytes : 0u)) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_params, &g_metal.cap_params,
                            job->params, params_bytes) != 0) goto done;

        int has_tex = (tex_data != NULL && tex_meta != NULL && tex_count > 0u && tex_data_bytes > 0u);
        if (has_tex) {
            uint64_t t_hash = bb_hash_bytes(tex_data, tex_data_bytes);
            uint64_t m_hash = bb_fnv1a_bytes(tex_meta, (size_t)tex_count * BB_PT_TEX_META_INTS * sizeof(uint32_t), 14695981039346656037ULL);
            int cache_hit = g_metal.cached_tex_valid
                && g_metal.buf_tex_data != nil
                && g_metal.buf_tex_meta != nil
                && g_metal.cached_tex_data_bytes == tex_data_bytes
                && g_metal.cached_tex_count == tex_count
                && g_metal.cached_tex_hash == t_hash
                && g_metal.cached_tex_meta_hash == m_hash;
            if (cache_hit) {
                g_metal.tex_cache_hits++;
            } else {
                if (bb_metal_upload(dev, &g_metal.buf_tex_data, &g_metal.cap_tex_data,
                                    tex_data, tdata_bytes) != 0) goto done;
                if (bb_metal_upload(dev, &g_metal.buf_tex_meta, &g_metal.cap_tex_meta,
                                    tex_meta, tmeta_bytes) != 0) goto done;
                g_metal.cached_tex_valid = 1;
                g_metal.cached_tex_hash = t_hash;
                g_metal.cached_tex_meta_hash = m_hash;
                g_metal.cached_tex_data_bytes = tex_data_bytes;
                g_metal.cached_tex_count = tex_count;
            }
        } else {
            if (g_metal.buf_tex_data == nil) {
                if (bb_metal_upload(dev, &g_metal.buf_tex_data, &g_metal.cap_tex_data, NULL, 64u) != 0) goto done;
            }
            if (g_metal.buf_tex_meta == nil) {
                if (bb_metal_upload(dev, &g_metal.buf_tex_meta, &g_metal.cap_tex_meta, NULL, 64u) != 0) goto done;
            }
        }

        id<MTLBuffer> buf_hdr = bb_metal_ensure_buf(dev, &g_metal.buf_hdr, &g_metal.cap_hdr, hdr_bytes);
        id<MTLBuffer> buf_out = bb_metal_ensure_buf(dev, &g_metal.buf_out, &g_metal.cap_out, out_bytes);
        if (!buf_hdr || !buf_out) {
            goto done;
        }

        int use_svgf = ((job->flags & BB_PT_FLAG_SVGF) != 0u)
            && !bb_env_is_disabled("BLENDER_BLOOD_SVGF")
            && g_metal.pso_svgf_temporal != nil
            && g_metal.pso_svgf_atrous != nil
            && g_metal.pso_svgf_tonemap != nil;

        size_t aov_bytes = use_svgf ? hdr_bytes : 64u;
        id<MTLBuffer> buf_aov_alb = bb_metal_ensure_buf(dev, &g_metal.buf_aov_albedo, &g_metal.cap_aov_albedo, aov_bytes);
        id<MTLBuffer> buf_aov_nrm = bb_metal_ensure_buf(dev, &g_metal.buf_aov_normal, &g_metal.cap_aov_normal, aov_bytes);
        id<MTLBuffer> buf_aov_pos = bb_metal_ensure_buf(dev, &g_metal.buf_aov_world_pos, &g_metal.cap_aov_world_pos, aov_bytes);
        if (!buf_aov_alb || !buf_aov_nrm || !buf_aov_pos) {
            goto done;
        }

        bb_svgf_cam_state cur_cam;
        memset(&cur_cam, 0, sizeof(cur_cam));
        int svgf_reset = 1;
        if (use_svgf) {
            if (!bb_metal_ensure_buf(dev, &g_metal.buf_svgf_prev_hdr, &g_metal.cap_svgf_prev_hdr, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_prev_moments, &g_metal.cap_svgf_prev_moments, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_prev_albedo, &g_metal.cap_svgf_prev_albedo, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_prev_normal, &g_metal.cap_svgf_prev_normal, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_accum_hdr, &g_metal.cap_svgf_accum_hdr, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_accum_moments, &g_metal.cap_svgf_accum_moments, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_ping, &g_metal.cap_svgf_ping, hdr_bytes) ||
                !bb_metal_ensure_buf(dev, &g_metal.buf_svgf_pong, &g_metal.cap_svgf_pong, hdr_bytes)) {
                use_svgf = 0;
            } else {
                bb_svgf_build_cam(job->params, job->width, job->height, &cur_cam);
                svgf_reset = (!g_metal.svgf_prev_valid ||
                              (job->flags & BB_PT_FLAG_SVGF_RESET) != 0u ||
                              g_metal.svgf_prev_w != job->width ||
                              g_metal.svgf_prev_h != job->height ||
                              bb_svgf_is_teleport(&g_metal.svgf_prev_cam, &cur_cam)) ? 1 : 0;
            }
        }

        bb_metal_uniforms uni;
        memset(&uni, 0, sizeof(uni));
        uni.node_count = (uint32_t)job->node_count;
        uni.tri_count = (uint32_t)job->tri_count;
        uni.mat_count = (uint32_t)job->mat_count;
        uni.light_count = (uint32_t)job->light_count;
        uni.width = job->width;
        uni.height = job->height;
        uni.samples = job->samples == 0u ? 1u : job->samples;
        uni.bounces = job->bounces == 0u ? 1u : job->bounces;
        uni.seed = job->seed;
        uni.flags = use_svgf ? (job->flags | BB_PT_FLAG_SVGF) : (job->flags & ~BB_PT_FLAG_SVGF);
        uni.env_w = (job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? job->env_w : 0u;
        uni.env_h = (job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? job->env_h : 0u;
        uni.tex_count = has_tex ? tex_count : 0u;
        uni.tex_data_bytes = has_tex
            ? (tex_data_bytes > 0xFFFFFFFFULL ? 0xFFFFFFFFu : (uint32_t)tex_data_bytes)
            : 0u;

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        if (!cmd) {
            goto done;
        }

        // Optional Hardware Ray Tracing acceleration structure build/reuse.
        int use_hwrt = 0;
        int blas_built = 0;
        if (bb_metal_should_use_hwrt_locked(job->tri_count)) {
            if (@available(macOS 11.0, *)) {
                int ar = bb_metal_prepare_accel_locked(dev, cmd, job, g_metal.cached_tris_hash);
                if (ar >= 0) {
                    use_hwrt = 1;
                    blas_built = (ar == 1);
                }
            }
        }

        // Pass 1: Path tracing (HW RT TLAS or SW BVH) to linear HDR (+ primary-hit AOVs for SVGF).
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            goto done;
        }
        id<MTLComputePipelineState> trace_pso = use_hwrt ? g_metal.pso_trace_hwrt : g_metal.pso_trace;
        [enc setComputePipelineState:trace_pso];
        [enc setBuffer:g_metal.buf_nodes    offset:0 atIndex:0];
        [enc setBuffer:g_metal.buf_tris     offset:0 atIndex:1];
        [enc setBuffer:g_metal.buf_tri_mats offset:0 atIndex:2];
        [enc setBuffer:g_metal.buf_mats     offset:0 atIndex:3];
        [enc setBuffer:g_metal.buf_lights   offset:0 atIndex:4];
        [enc setBuffer:g_metal.buf_env      offset:0 atIndex:5];
        [enc setBuffer:g_metal.buf_params   offset:0 atIndex:6];
        [enc setBuffer:g_metal.buf_tex_data offset:0 atIndex:7];
        [enc setBuffer:g_metal.buf_tex_meta offset:0 atIndex:8];
        [enc setBytes:&uni length:sizeof(uni) atIndex:9];
        [enc setBuffer:buf_hdr              offset:0 atIndex:10];
        [enc setBuffer:buf_aov_alb          offset:0 atIndex:11];
        [enc setBuffer:buf_aov_nrm          offset:0 atIndex:12];
        [enc setBuffer:buf_aov_pos          offset:0 atIndex:13];
        if (use_hwrt) {
            if (@available(macOS 11.0, *)) {
                [enc setAccelerationStructure:g_metal.tlas atBufferIndex:14];
                [enc useResource:g_metal.blas usage:MTLResourceUsageRead];
            }
        }

        NSUInteger max_t_trace = trace_pso.maxTotalThreadsPerThreadgroup;
        NSUInteger tx = 8u;
        NSUInteger ty = 8u;
        if (tx * ty > max_t_trace) {
            tx = max_t_trace >= 32u ? 8u : 1u;
            ty = max_t_trace / tx;
            if (ty == 0u) ty = 1u;
        }
        MTLSize tg_trace = MTLSizeMake(tx, ty, 1u);
        MTLSize grid_trace = MTLSizeMake(
            ((NSUInteger)job->width + tx - 1u) / tx,
            ((NSUInteger)job->height + ty - 1u) / ty,
            1u
        );
        [enc dispatchThreadgroups:grid_trace threadsPerThreadgroup:tg_trace];
        [enc endEncoding];

        if (use_svgf) {
            bb_metal_svgf_uniforms suni;
            memset(&suni, 0, sizeof(suni));
            suni.width = job->width;
            suni.height = job->height;
            suni.reset = (uint32_t)svgf_reset;
            suni.step = 1u;
            memcpy(suni.prev_vp_r0, g_metal.svgf_prev_cam.vp_r0, sizeof(suni.prev_vp_r0));
            memcpy(suni.prev_vp_r1, g_metal.svgf_prev_cam.vp_r1, sizeof(suni.prev_vp_r1));
            memcpy(suni.prev_vp_r2, g_metal.svgf_prev_cam.vp_r2, sizeof(suni.prev_vp_r2));
            suni.prev_eye_fov[0] = g_metal.svgf_prev_cam.eye[0];
            suni.prev_eye_fov[1] = g_metal.svgf_prev_cam.eye[1];
            suni.prev_eye_fov[2] = g_metal.svgf_prev_cam.eye[2];
            suni.prev_eye_fov[3] = g_metal.svgf_prev_cam.fov_deg;
            suni.cur_eye_fov[0] = cur_cam.eye[0];
            suni.cur_eye_fov[1] = cur_cam.eye[1];
            suni.cur_eye_fov[2] = cur_cam.eye[2];
            suni.cur_eye_fov[3] = cur_cam.fov_deg;
            suni.prev_fwd[0] = g_metal.svgf_prev_cam.fwd[0];
            suni.prev_fwd[1] = g_metal.svgf_prev_cam.fwd[1];
            suni.prev_fwd[2] = g_metal.svgf_prev_cam.fwd[2];
            suni.cur_fwd[0] = cur_cam.fwd[0];
            suni.cur_fwd[1] = cur_cam.fwd[1];
            suni.cur_fwd[2] = cur_cam.fwd[2];
            suni.alpha_min = 0.2f;
            suni.depth_thresh = 0.10f;
            suni.normal_thresh = 0.85f;

            MTLSize tg_pp = MTLSizeMake(16u, 16u, 1u);
            MTLSize grid_pp = MTLSizeMake(
                ((NSUInteger)job->width + 15u) / 16u,
                ((NSUInteger)job->height + 15u) / 16u,
                1u
            );

            // SVGF Pass 2: temporal reprojection & moment clamping.
            id<MTLComputeCommandEncoder> e_tmp = [cmd computeCommandEncoder];
            if (!e_tmp) goto done;
            [e_tmp setComputePipelineState:g_metal.pso_svgf_temporal];
            [e_tmp setBuffer:buf_hdr                        offset:0 atIndex:0];
            [e_tmp setBuffer:buf_aov_alb                    offset:0 atIndex:1];
            [e_tmp setBuffer:buf_aov_nrm                    offset:0 atIndex:2];
            [e_tmp setBuffer:buf_aov_pos                    offset:0 atIndex:3];
            [e_tmp setBuffer:g_metal.buf_svgf_prev_hdr      offset:0 atIndex:4];
            [e_tmp setBuffer:g_metal.buf_svgf_prev_moments  offset:0 atIndex:5];
            [e_tmp setBuffer:g_metal.buf_svgf_prev_albedo   offset:0 atIndex:6];
            [e_tmp setBuffer:g_metal.buf_svgf_prev_normal   offset:0 atIndex:7];
            [e_tmp setBuffer:g_metal.buf_svgf_accum_hdr     offset:0 atIndex:8];
            [e_tmp setBuffer:g_metal.buf_svgf_accum_moments offset:0 atIndex:9];
            [e_tmp setBuffer:g_metal.buf_svgf_ping          offset:0 atIndex:10];
            [e_tmp setBytes:&suni length:sizeof(suni) atIndex:11];
            [e_tmp dispatchThreadgroups:grid_pp threadsPerThreadgroup:tg_pp];
            [e_tmp endEncoding];

            // SVGF Pass 3 (3 iterations): edge-stopping A-Trous wavelet filter (steps 1, 2, 4).
            const uint32_t steps[3] = { 1u, 2u, 4u };
            id<MTLBuffer> src_cv = g_metal.buf_svgf_ping;
            id<MTLBuffer> dst_cv = g_metal.buf_svgf_pong;
            for (int it = 0; it < 3; ++it) {
                suni.step = steps[it];
                id<MTLComputeCommandEncoder> e_at = [cmd computeCommandEncoder];
                if (!e_at) goto done;
                [e_at setComputePipelineState:g_metal.pso_svgf_atrous];
                [e_at setBuffer:src_cv      offset:0 atIndex:0];
                [e_at setBuffer:buf_aov_alb offset:0 atIndex:1];
                [e_at setBuffer:buf_aov_nrm offset:0 atIndex:2];
                [e_at setBuffer:dst_cv      offset:0 atIndex:3];
                [e_at setBytes:&suni length:sizeof(suni) atIndex:4];
                [e_at dispatchThreadgroups:grid_pp threadsPerThreadgroup:tg_pp];
                [e_at endEncoding];
                id<MTLBuffer> tmp = src_cv; src_cv = dst_cv; dst_cv = tmp;
            }
            // After 3 swaps, `src_cv` holds the final filtered HDR+variance buffer (`pong`).

            // SVGF Pass 4: ACES filmic tonemap to uchar4 RGBA.
            id<MTLComputeCommandEncoder> e_tm = [cmd computeCommandEncoder];
            if (!e_tm) goto done;
            [e_tm setComputePipelineState:g_metal.pso_svgf_tonemap];
            [e_tm setBuffer:src_cv  offset:0 atIndex:0];
            [e_tm setBuffer:buf_hdr offset:0 atIndex:1];
            [e_tm setBuffer:buf_out offset:0 atIndex:2];
            [e_tm setBytes:&suni length:sizeof(suni) atIndex:3];
            [e_tm dispatchThreadgroups:grid_pp threadsPerThreadgroup:tg_pp];
            [e_tm endEncoding];
        } else {
            // Standard Pass 2: edge-preserving 3x3 bilateral denoise + ACES tonemap.
            id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoder];
            if (!enc2) {
                goto done;
            }
            [enc2 setComputePipelineState:g_metal.pso_tonemap];
            [enc2 setBuffer:buf_hdr offset:0 atIndex:0];
            [enc2 setBuffer:buf_out offset:0 atIndex:1];
            [enc2 setBytes:&uni length:sizeof(uni) atIndex:2];

            NSUInteger max_t_tm = g_metal.pso_tonemap.maxTotalThreadsPerThreadgroup;
            NSUInteger tmx = 16u;
            NSUInteger tmy = 16u;
            if (tmx * tmy > max_t_tm) {
                tmx = max_t_tm >= 64u ? 8u : 1u;
                tmy = max_t_tm / tmx;
                if (tmy == 0u) tmy = 1u;
            }
            MTLSize tg_tm = MTLSizeMake(tmx, tmy, 1u);
            MTLSize grid_tm = MTLSizeMake(
                ((NSUInteger)job->width + tmx - 1u) / tmx,
                ((NSUInteger)job->height + tmy - 1u) / tmy,
                1u
            );
            [enc2 dispatchThreadgroups:grid_tm threadsPerThreadgroup:tg_tm];
            [enc2 endEncoding];
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            if (blas_built) {
                g_metal.cached_blas_valid = 0;
            }
            goto done;
        }
        if (blas_built) {
            g_metal.cached_blas_valid = 1;
        }

        if (use_svgf) {
            // O(1) buffer pointer swap for next frame's temporal history (zero GPU/CPU copy).
            bb_swap_buf_pair(&g_metal.buf_svgf_prev_hdr, &g_metal.cap_svgf_prev_hdr,
                             &g_metal.buf_svgf_accum_hdr, &g_metal.cap_svgf_accum_hdr);
            bb_swap_buf_pair(&g_metal.buf_svgf_prev_moments, &g_metal.cap_svgf_prev_moments,
                             &g_metal.buf_svgf_accum_moments, &g_metal.cap_svgf_accum_moments);
            bb_swap_buf_pair(&g_metal.buf_svgf_prev_albedo, &g_metal.cap_svgf_prev_albedo,
                             &g_metal.buf_aov_albedo, &g_metal.cap_aov_albedo);
            bb_swap_buf_pair(&g_metal.buf_svgf_prev_normal, &g_metal.cap_svgf_prev_normal,
                             &g_metal.buf_aov_normal, &g_metal.cap_aov_normal);
            g_metal.svgf_prev_valid = 1;
            g_metal.svgf_prev_w = job->width;
            g_metal.svgf_prev_h = job->height;
            g_metal.svgf_prev_cam = cur_cam;
        }

        memcpy(job->out_rgba, buf_out.contents, out_bytes);
        rc = 0;
    }

done:
    pthread_mutex_unlock(&g_metal.mu);
    return rc;
}

int32_t bb_metal_render_pt(const bb_pt_job *job) {
    return bb_metal_render_pt_tex(job, NULL, 0u, NULL, 0u);
}
