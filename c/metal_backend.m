// Native Apple Silicon Metal GPU compute backend for blender-blood.
// Compiled exclusively on macOS with ARC (-fobjc-arc) and linked against
// Metal.framework and Foundation.framework. Zero external shader files are
// required at runtime: the MSL source is embedded from c/kernels/pt_bvh_metal_src.h.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} bb_metal_uniforms;

typedef struct {
    pthread_mutex_t mu;
    int probed;
    int available;
    int kernel_ready;
    int unified_memory;
    int raytracing_hw;
    uint64_t working_set_mb;
    uint64_t max_buffer_mb;
    char name[256];

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_trace;
    id<MTLComputePipelineState> pso_tonemap;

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
} bb_metal_state;

static bb_metal_state g_metal = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .probed = 0,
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
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib || err) {
            g_metal.queue = nil;
            g_metal.device = nil;
            return;
        }

        id<MTLFunction> fn_trace = [lib newFunctionWithName:@"bb_pt_bvh_kernel"];
        id<MTLFunction> fn_tonemap = [lib newFunctionWithName:@"bb_pt_denoise_tonemap_kernel"];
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
        g_metal.kernel_ready = 1;
        g_metal.available = 1;
    }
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

        if (bb_metal_upload(dev, &g_metal.buf_nodes, &g_metal.cap_nodes,
                            (job->node_count > 0u ? job->nodes : NULL), nodes_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_tris, &g_metal.cap_tris,
                            (job->tri_count > 0u ? job->tris : NULL), tris_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_tri_mats, &g_metal.cap_tri_mats,
                            (job->tri_count > 0u ? job->tri_mats : NULL), tm_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_mats, &g_metal.cap_mats,
                            (job->mat_count > 0u ? job->mats : NULL), mats_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_lights, &g_metal.cap_lights,
                            (job->light_count > 0u ? job->lights : NULL), lights_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_env, &g_metal.cap_env,
                            ((job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? job->env_rgb : NULL), env_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_params, &g_metal.cap_params,
                            job->params, params_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_tex_data, &g_metal.cap_tex_data,
                            (tex_count > 0u ? tex_data : NULL), tdata_bytes) != 0) goto done;
        if (bb_metal_upload(dev, &g_metal.buf_tex_meta, &g_metal.cap_tex_meta,
                            (tex_count > 0u ? tex_meta : NULL), tmeta_bytes) != 0) goto done;

        id<MTLBuffer> buf_hdr = bb_metal_ensure_buf(dev, &g_metal.buf_hdr, &g_metal.cap_hdr, hdr_bytes);
        id<MTLBuffer> buf_out = bb_metal_ensure_buf(dev, &g_metal.buf_out, &g_metal.cap_out, out_bytes);
        if (!buf_hdr || !buf_out) {
            goto done;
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
        uni.flags = job->flags;
        uni.env_w = (job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? job->env_w : 0u;
        uni.env_h = (job->env_rgb && job->env_w > 0u && job->env_h > 0u) ? job->env_h : 0u;
        uni.tex_count = (tex_data && tex_meta) ? tex_count : 0u;

        id<MTLCommandBuffer> cmd = [g_metal.queue commandBuffer];
        if (!cmd) {
            goto done;
        }

        // Pass 1: BVH path tracing to linear HDR float4 buffer.
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            goto done;
        }
        [enc setComputePipelineState:g_metal.pso_trace];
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

        NSUInteger max_t_trace = g_metal.pso_trace.maxTotalThreadsPerThreadgroup;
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

        // Pass 2: Edge-preserving 3x3 bilateral denoise + ACES filmic tonemap to uchar4 RGBA.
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

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            goto done;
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
