// Portable multi-threaded work-stealing tile scheduler and CPU BVH path-tracer
// kernel for blender-blood (POSIX pthreads on macOS/Linux, Win32 threads on Windows).

#include "render_mt.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

#define BB_MAX_THREADS 256u
#define BB_PI 3.14159265358979323846f
#define BB_TAU 6.28318530717958647692f

// ---------------------------------------------------------------------------
// Portable atomic counter & thread pool
// ---------------------------------------------------------------------------

typedef struct {
#if defined(_MSC_VER)
    volatile LONG64 value;
#else
    uint64_t value;
#endif
} bb_atomic_u64;

static inline uint64_t bb_atomic_inc(bb_atomic_u64 *a) {
#if defined(_MSC_VER)
    return (uint64_t)(InterlockedIncrement64(&a->value) - 1);
#else
    return __atomic_fetch_add(&a->value, 1u, __ATOMIC_RELAXED);
#endif
}

uint32_t bb_mt_cpu_count(void) {
#if defined(__APPLE__)
    uint64_t n = 0;
    size_t len = sizeof(n);
    if (sysctlbyname("hw.logicalcpu", &n, &len, NULL, 0) == 0) {
        if (len == 4) {
            uint32_t n32 = 0;
            memcpy(&n32, &n, sizeof(n32));
            if (n32 > 0) return n32;
        } else if (n > 0) {
            return (n > BB_MAX_THREADS) ? BB_MAX_THREADS : (uint32_t)n;
        }
    }
    return 1u;
#elif defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    if (info.dwNumberOfProcessors == 0) return 1u;
    return (info.dwNumberOfProcessors > BB_MAX_THREADS) ? BB_MAX_THREADS : (uint32_t)info.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0) return 1u;
    return ((uint64_t)n > BB_MAX_THREADS) ? BB_MAX_THREADS : (uint32_t)n;
#endif
}

int32_t bb_mt_backend_id(void) {
#if defined(_WIN32)
    return 2; // win32
#else
    return 1; // pthreads
#endif
}

static uint32_t bb_resolve_threads(uint32_t requested, uint32_t work_items) {
    uint32_t n = (requested == 0u) ? bb_mt_cpu_count() : requested;
    if (n == 0u) n = 1u;
    if (n > BB_MAX_THREADS) n = BB_MAX_THREADS;
    if (work_items > 0u && n > work_items) n = work_items;
    return n;
}

typedef struct {
    bb_atomic_u64 next;
    uint32_t total_rows;
    uint32_t chunk_rows;
    uint32_t total_chunks;
    bb_row_cb cb;
    void *ctx;
} bb_row_state;

typedef struct {
    bb_atomic_u64 next;
    uint32_t width;
    uint32_t height;
    uint32_t tile_size;
    uint32_t tiles_x;
    uint32_t total_tiles;
    bb_tile_cb cb;
    void *ctx;
} bb_tile_state;

static void bb_row_worker_body(bb_row_state *st) {
    for (;;) {
        uint64_t idx = bb_atomic_inc(&st->next);
        if (idx >= (uint64_t)st->total_chunks) break;
        uint32_t y0 = (uint32_t)idx * st->chunk_rows;
        uint32_t y1 = y0 + st->chunk_rows;
        if (y1 > st->total_rows) y1 = st->total_rows;
        st->cb(y0, y1, st->ctx);
    }
}

static void bb_tile_worker_body(bb_tile_state *st) {
    for (;;) {
        uint64_t idx = bb_atomic_inc(&st->next);
        if (idx >= (uint64_t)st->total_tiles) break;
        uint32_t ty = (uint32_t)idx / st->tiles_x;
        uint32_t tx = (uint32_t)idx - ty * st->tiles_x;
        uint32_t x0 = tx * st->tile_size;
        uint32_t y0 = ty * st->tile_size;
        uint32_t x1 = x0 + st->tile_size;
        uint32_t y1 = y0 + st->tile_size;
        if (x1 > st->width) x1 = st->width;
        if (y1 > st->height) y1 = st->height;
        st->cb(tx, ty, x0, y0, x1, y1, st->ctx);
    }
}

#if defined(_WIN32)
static DWORD WINAPI bb_row_thread_proc(LPVOID arg) {
    bb_row_worker_body((bb_row_state *)arg);
    return 0;
}
static DWORD WINAPI bb_tile_thread_proc(LPVOID arg) {
    bb_tile_worker_body((bb_tile_state *)arg);
    return 0;
}
#else
static void *bb_row_thread_proc(void *arg) {
    bb_row_worker_body((bb_row_state *)arg);
    return NULL;
}
static void *bb_tile_thread_proc(void *arg) {
    bb_tile_worker_body((bb_tile_state *)arg);
    return NULL;
}
#endif

int32_t bb_mt_run_rows_c(uint32_t total_rows, uint32_t chunk_rows, uint32_t requested_threads, bb_row_cb cb, void *ctx) {
    if (!cb) return -1;
    if (total_rows == 0u) return 0;
    if (chunk_rows == 0u) chunk_rows = 8u;
    uint32_t total_chunks = (total_rows + chunk_rows - 1u) / chunk_rows;
    uint32_t nthreads = bb_resolve_threads(requested_threads, total_chunks);

    bb_row_state st;
    memset(&st, 0, sizeof(st));
    st.total_rows = total_rows;
    st.chunk_rows = chunk_rows;
    st.total_chunks = total_chunks;
    st.cb = cb;
    st.ctx = ctx;

    if (nthreads <= 1u) {
        bb_row_worker_body(&st);
        return 0;
    }

#if defined(_WIN32)
    HANDLE handles[BB_MAX_THREADS];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < nthreads - 1u; ++i) {
        HANDLE h = CreateThread(NULL, 0, bb_row_thread_proc, &st, 0, NULL);
        if (h) handles[spawned++] = h;
    }
    bb_row_worker_body(&st);
    if (spawned > 0) {
        WaitForMultipleObjects(spawned > MAXIMUM_WAIT_OBJECTS ? MAXIMUM_WAIT_OBJECTS : spawned, handles, TRUE, INFINITE);
        for (uint32_t i = MAXIMUM_WAIT_OBJECTS; i < spawned; ++i) {
            WaitForSingleObject(handles[i], INFINITE);
        }
        for (uint32_t i = 0; i < spawned; ++i) {
            CloseHandle(handles[i]);
        }
    }
#else
    pthread_t threads[BB_MAX_THREADS];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < nthreads - 1u; ++i) {
        if (pthread_create(&threads[spawned], NULL, bb_row_thread_proc, &st) == 0) {
            spawned++;
        }
    }
    bb_row_worker_body(&st);
    for (uint32_t i = 0; i < spawned; ++i) {
        pthread_join(threads[i], NULL);
    }
#endif
    return 0;
}

int32_t bb_mt_run_tiles_c(uint32_t width, uint32_t height, uint32_t tile_size, uint32_t requested_threads, bb_tile_cb cb, void *ctx) {
    if (!cb) return -1;
    if (width == 0u || height == 0u) return 0;
    if (tile_size == 0u) tile_size = 32u;
    uint32_t tiles_x = (width + tile_size - 1u) / tile_size;
    uint32_t tiles_y = (height + tile_size - 1u) / tile_size;
    uint32_t total_tiles = tiles_x * tiles_y;
    uint32_t nthreads = bb_resolve_threads(requested_threads, total_tiles);

    bb_tile_state st;
    memset(&st, 0, sizeof(st));
    st.width = width;
    st.height = height;
    st.tile_size = tile_size;
    st.tiles_x = tiles_x;
    st.total_tiles = total_tiles;
    st.cb = cb;
    st.ctx = ctx;

    if (nthreads <= 1u) {
        bb_tile_worker_body(&st);
        return 0;
    }

#if defined(_WIN32)
    HANDLE handles[BB_MAX_THREADS];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < nthreads - 1u; ++i) {
        HANDLE h = CreateThread(NULL, 0, bb_tile_thread_proc, &st, 0, NULL);
        if (h) handles[spawned++] = h;
    }
    bb_tile_worker_body(&st);
    if (spawned > 0) {
        WaitForMultipleObjects(spawned > MAXIMUM_WAIT_OBJECTS ? MAXIMUM_WAIT_OBJECTS : spawned, handles, TRUE, INFINITE);
        for (uint32_t i = MAXIMUM_WAIT_OBJECTS; i < spawned; ++i) {
            WaitForSingleObject(handles[i], INFINITE);
        }
        for (uint32_t i = 0; i < spawned; ++i) {
            CloseHandle(handles[i]);
        }
    }
#else
    pthread_t threads[BB_MAX_THREADS];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < nthreads - 1u; ++i) {
        if (pthread_create(&threads[spawned], NULL, bb_tile_thread_proc, &st) == 0) {
            spawned++;
        }
    }
    bb_tile_worker_body(&st);
    for (uint32_t i = 0; i < spawned; ++i) {
        pthread_join(threads[i], NULL);
    }
#endif
    return 0;
}

int32_t bb_mt_parallel_for_rows(
    uint32_t total_rows,
    uint32_t chunk_rows,
    uint32_t requested_threads,
    uint64_t cb_fn_addr,
    uint64_t ctx_addr
) {
    bb_row_cb cb = (bb_row_cb)(uintptr_t)cb_fn_addr;
    void *ctx = (void *)(uintptr_t)ctx_addr;
    return bb_mt_run_rows_c(total_rows, chunk_rows, requested_threads, cb, ctx);
}

int32_t bb_mt_dispatch_tiles(
    uint32_t width,
    uint32_t height,
    uint32_t tile_size,
    uint32_t requested_threads,
    uint64_t cb_fn_addr,
    uint64_t ctx_addr
) {
    bb_tile_cb cb = (bb_tile_cb)(uintptr_t)cb_fn_addr;
    void *ctx = (void *)(uintptr_t)ctx_addr;
    return bb_mt_run_tiles_c(width, height, tile_size, requested_threads, cb, ctx);
}

// ---------------------------------------------------------------------------
// Minimal float3 vector math & fast PCG32 RNG
// ---------------------------------------------------------------------------

typedef struct { float x, y, z; } bb_v3;

static inline bb_v3 v3(float x, float y, float z) { bb_v3 r = { x, y, z }; return r; }
static inline bb_v3 v3_add(bb_v3 a, bb_v3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline bb_v3 v3_sub(bb_v3 a, bb_v3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline bb_v3 v3_mul(bb_v3 a, bb_v3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline bb_v3 v3_scale(bb_v3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(bb_v3 a, bb_v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline bb_v3 v3_cross(bb_v3 a, bb_v3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline bb_v3 v3_norm(bb_v3 a) {
    float l2 = v3_dot(a, a);
    if (l2 <= 1.0e-12f) return v3(0.0f, 1.0f, 0.0f);
    return v3_scale(a, 1.0f / sqrtf(l2));
}
static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

static inline float bb_f32_from_i32(int32_t v) {
    float f = 0.0f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

static inline int32_t bb_i32_from_f32(float f) {
    int32_t v = 0;
    memcpy(&v, &f, sizeof(v));
    return v;
}

static inline uint32_t bb_u32_from_f32(float f) {
    uint32_t v = 0;
    memcpy(&v, &f, sizeof(v));
    return v;
}

static inline uint32_t bb_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline float bb_rng_f32(uint32_t *state) {
    uint32_t s = (*state = (*state) * 747796405u + 2891336453u);
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return (float)(w >> 8u) * (1.0f / 16777216.0f);
}

static inline void bb_onb(bb_v3 n, bb_v3 *t, bb_v3 *b) {
    float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n.z);
    float d = n.x * n.y * a;
    *t = v3(1.0f + sign * n.x * n.x * a, sign * d, -sign * n.x);
    *b = v3(d, sign + n.y * n.y * a, -n.y);
}

static inline bb_v3 bb_sample_cos_hemi(bb_v3 n, float u1, float u2) {
    float r = sqrtf(u1);
    float phi = BB_TAU * u2;
    float x = r * cosf(phi);
    float y = r * sinf(phi);
    float z = sqrtf(fmaxf(0.0f, 1.0f - u1));
    bb_v3 t, b;
    bb_onb(n, &t, &b);
    return v3_norm(v3_add(v3_add(v3_scale(t, x), v3_scale(b, y)), v3_scale(n, z)));
}

static inline bb_v3 bb_sample_ggx_half(bb_v3 n, float alpha, float u1, float u2) {
    float a2 = alpha * alpha;
    float cos_t = sqrtf(fmaxf(0.0f, (1.0f - u1) / (1.0f + (a2 - 1.0f) * u1)));
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    float phi = BB_TAU * u2;
    bb_v3 t, b;
    bb_onb(n, &t, &b);
    return v3_norm(v3_add(v3_add(v3_scale(t, sin_t * cosf(phi)), v3_scale(b, sin_t * sinf(phi))), v3_scale(n, cos_t)));
}

static inline bb_v3 bb_aces(bb_v3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    bb_v3 r;
    r.x = clampf((x.x * (a * x.x + b)) / (x.x * (c * x.x + d) + e), 0.0f, 1.0f);
    r.y = clampf((x.y * (a * x.y + b)) / (x.y * (c * x.y + d) + e), 0.0f, 1.0f);
    r.z = clampf((x.z * (a * x.z + b)) / (x.z * (c * x.z + d) + e), 0.0f, 1.0f);
    return r;
}

static inline uint8_t bb_lin_to_srgb_u8(float x) {
    x = clampf(x, 0.0f, 1.0f);
    float s = (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
    int v = (int)(s * 255.0f + 0.5f);
    if (v < 0) v = 0;
    if (v > 255) v = 255;
    return (uint8_t)v;
}

static inline float bb_srgb_to_lin(float c) {
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : powf(fmaxf((c + 0.055f) * (1.0f / 1.055f), 0.0f), 2.4f);
}

static inline void bb_unpack_mat_tex_indices(float raw, int32_t *out_albedo, int32_t *out_rough) {
    if (raw < 0.0f) {
        *out_albedo = -1;
        *out_rough = -1;
        return;
    }
    if (raw < 65536.0f) {
        *out_albedo = (int32_t)raw;
        *out_rough = -1;
        return;
    }
    uint32_t code = (uint32_t)(raw - 65536.0f + 0.5f);
    uint32_t ap1 = code & 0x7FFu;
    uint32_t rp1 = (code >> 11u) & 0x7FFu;
    *out_albedo = (ap1 == 0u) ? -1 : (int32_t)(ap1 - 1u);
    *out_rough  = (rp1 == 0u) ? -1 : (int32_t)(rp1 - 1u);
}

typedef struct {
    float x, y, z, w;
} bb_v4;

static inline bb_v4 v4(float x, float y, float z, float w) { bb_v4 r = {x, y, z, w}; return r; }

static inline bb_v4 bb_tex_fetch_rgba(
    const uint8_t *tex_data,
    size_t byte_offset,
    uint32_t tw,
    uint32_t bpp,
    uint32_t px,
    uint32_t py,
    int is_linear
) {
    size_t idx = byte_offset + ((size_t)py * (size_t)tw + (size_t)px) * (size_t)bpp;
    float r = (float)tex_data[idx] * (1.0f / 255.0f);
    float g = (float)tex_data[idx + 1u] * (1.0f / 255.0f);
    float b = (float)tex_data[idx + 2u] * (1.0f / 255.0f);
    float a = (bpp >= 4u) ? ((float)tex_data[idx + 3u] * (1.0f / 255.0f)) : 1.0f;
    if (is_linear) {
        return v4(r, g, b, a);
    }
    return v4(bb_srgb_to_lin(r), bb_srgb_to_lin(g), bb_srgb_to_lin(b), a);
}

static bb_v4 bb_sample_tex_bilinear_rgba(
    const bb_pt_job *job,
    int32_t tex_idx,
    float u_in,
    float v_in,
    int force_linear
) {
    if (!job->tex_data || !job->tex_meta || tex_idx < 0 || (uint32_t)tex_idx >= job->tex_count) {
        return v4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    size_t base_m = (size_t)tex_idx * BB_PT_TEX_META_INTS;
    size_t byte_offset = (size_t)job->tex_meta[base_m];
    uint32_t tw = job->tex_meta[base_m + 1u];
    uint32_t th = job->tex_meta[base_m + 2u];
    uint32_t flags = job->tex_meta[base_m + 3u];
    if (tw == 0u || th == 0u) return v4(1.0f, 1.0f, 1.0f, 1.0f);
    uint32_t bpp = ((flags & BB_TEX_FLAG_RGB8) != 0u) ? 3u : 4u;
    size_t tex_bytes = (size_t)tw * (size_t)th * (size_t)bpp;
    if (byte_offset > job->tex_data_bytes || tex_bytes > job->tex_data_bytes - byte_offset) {
        return v4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    float u = u_in - floorf(u_in);
    float v = v_in - floorf(v_in);
    if ((flags & BB_TEX_FLAG_FLIP_V) != 0u) v = 1.0f - v;

    float fx = u * (float)tw - 0.5f;
    float fy = v * (float)th - 0.5f;
    int32_t x0 = (int32_t)floorf(fx);
    int32_t y0 = (int32_t)floorf(fy);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int32_t itw = (int32_t)tw;
    int32_t ith = (int32_t)th;
    uint32_t ix0 = (uint32_t)(((x0 % itw) + itw) % itw);
    uint32_t iy0 = (uint32_t)(((y0 % ith) + ith) % ith);
    uint32_t ix1 = (ix0 + 1u < tw) ? (ix0 + 1u) : 0u;
    uint32_t iy1 = (iy0 + 1u < th) ? (iy0 + 1u) : 0u;

    int is_linear = force_linear || ((flags & BB_TEX_FLAG_LINEAR) != 0u);
    bb_v4 c00 = bb_tex_fetch_rgba(job->tex_data, byte_offset, tw, bpp, ix0, iy0, is_linear);
    bb_v4 c10 = bb_tex_fetch_rgba(job->tex_data, byte_offset, tw, bpp, ix1, iy0, is_linear);
    bb_v4 c01 = bb_tex_fetch_rgba(job->tex_data, byte_offset, tw, bpp, ix0, iy1, is_linear);
    bb_v4 c11 = bb_tex_fetch_rgba(job->tex_data, byte_offset, tw, bpp, ix1, iy1, is_linear);
    bb_v4 cx0 = v4(lerpf(c00.x, c10.x, tx), lerpf(c00.y, c10.y, tx), lerpf(c00.z, c10.z, tx), lerpf(c00.w, c10.w, tx));
    bb_v4 cx1 = v4(lerpf(c01.x, c11.x, tx), lerpf(c01.y, c11.y, tx), lerpf(c01.z, c11.z, tx), lerpf(c01.w, c11.w, tx));
    return v4(lerpf(cx0.x, cx1.x, ty), lerpf(cx0.y, cx1.y, ty), lerpf(cx0.z, cx1.z, ty), lerpf(cx0.w, cx1.w, ty));
}

static inline bb_v3 bb_sample_tex_bilinear(
    const bb_pt_job *job,
    int32_t tex_idx,
    float u_in,
    float v_in,
    int force_linear
) {
    bb_v4 c = bb_sample_tex_bilinear_rgba(job, tex_idx, u_in, v_in, force_linear);
    return v3(c.x, c.y, c.z);
}

// ---------------------------------------------------------------------------
// Environment (equirectangular HDR or procedural studio softbox dome)
// ---------------------------------------------------------------------------

static bb_v3 bb_eval_env(const bb_pt_job *job, bb_v3 dir) {
    float rot = job->params[12];
    float cr = cosf(rot), sr = sinf(rot);
    bb_v3 d = v3(dir.x * cr + dir.z * sr, dir.y, -dir.x * sr + dir.z * cr);
    float strength = job->params[11];
    if (strength <= 0.0f) strength = 1.0f;

    if (job->env_rgb && job->env_w > 0u && job->env_h > 0u) {
        float u = atan2f(d.z, d.x) / BB_TAU + 0.5f;
        float v = acosf(clampf(d.y, -1.0f, 1.0f)) / BB_PI;
        u = u - floorf(u);
        int x = (int)(u * (float)(job->env_w - 1u));
        int y = (int)(clampf(v, 0.0f, 1.0f) * (float)(job->env_h - 1u));
        size_t idx = ((size_t)y * (size_t)job->env_w + (size_t)x) * 3u;
        return v3(
            job->env_rgb[idx] * strength,
            job->env_rgb[idx + 1u] * strength,
            job->env_rgb[idx + 2u] * strength
        );
    }

    // Procedural studio softbox dome (zero-dep fallback)
    float t = clampf(d.y * 0.5f + 0.5f, 0.0f, 1.0f);
    bb_v3 c = v3(lerpf(0.08f, 0.34f, t), lerpf(0.09f, 0.38f, t), lerpf(0.12f, 0.46f, t));
    bb_v3 key_d = v3_norm(v3(0.55f, 0.78f, 0.42f));
    bb_v3 fill_d = v3_norm(v3(-0.72f, 0.35f, 0.58f));
    bb_v3 rim_d = v3_norm(v3(-0.20f, 0.45f, -0.87f));
    float k = powf(fmaxf(0.0f, v3_dot(d, key_d)), 20.0f) * 3.8f;
    float f = powf(fmaxf(0.0f, v3_dot(d, fill_d)), 10.0f) * 1.4f;
    float r = powf(fmaxf(0.0f, v3_dot(d, rim_d)), 28.0f) * 2.8f;
    c = v3_add(c, v3(k * 1.06f, k * 0.99f, k * 0.91f));
    c = v3_add(c, v3(f * 0.72f, f * 0.86f, f * 1.12f));
    c = v3_add(c, v3(r * 0.78f, r * 0.88f, r * 1.08f));
    return v3_scale(c, strength);
}

// ---------------------------------------------------------------------------
// BVH Traversal (Ray-AABB slab + Möller-Trumbore)
// ---------------------------------------------------------------------------

typedef struct {
    float t;
    float u;
    float v;
    int32_t tri_idx;
    int is_floor;
    bb_v3 pos;
    bb_v3 nrm;
    float uv_x;
    float uv_y;
} bb_hit;

static inline int bb_ray_aabb_t(bb_v3 ro, bb_v3 inv_d, bb_v3 bmin, bb_v3 bmax, float tmax, float *out_tmin) {
    float tx0 = (bmin.x - ro.x) * inv_d.x;
    float tx1 = (bmax.x - ro.x) * inv_d.x;
    float tmin = fminf(tx0, tx1);
    float thit = fmaxf(tx0, tx1);

    float ty0 = (bmin.y - ro.y) * inv_d.y;
    float ty1 = (bmax.y - ro.y) * inv_d.y;
    tmin = fmaxf(tmin, fminf(ty0, ty1));
    thit = fminf(thit, fmaxf(ty0, ty1));

    float tz0 = (bmin.z - ro.z) * inv_d.z;
    float tz1 = (bmax.z - ro.z) * inv_d.z;
    tmin = fmaxf(tmin, fminf(tz0, tz1));
    thit = fminf(thit, fmaxf(tz0, tz1));

    *out_tmin = tmin;
    return thit >= fmaxf(tmin, 0.0f) && tmin <= tmax;
}

static inline int bb_ray_aabb(bb_v3 ro, bb_v3 inv_d, bb_v3 bmin, bb_v3 bmax, float tmax) {
    float tmin = 0.0f;
    return bb_ray_aabb_t(ro, inv_d, bmin, bmax, tmax, &tmin);
}

static inline int32_t bb_decode_right_child(int32_t rc) {
    uint32_t bits;
    memcpy(&bits, &rc, sizeof(bits));
    if ((bits & 0xC0000000u) == 0x80000000u) {
        return (int32_t)(bits & 0x3FFFFFFFu);
    }
    return -rc;
}

static inline int bb_ray_tri(bb_v3 ro, bb_v3 rd, const float *tri, float tmax, float *out_t, float *out_u, float *out_v) {
    bb_v3 p0 = v3(tri[0], tri[1], tri[2]);
    bb_v3 e1 = v3(tri[3], tri[4], tri[5]);
    bb_v3 e2 = v3(tri[6], tri[7], tri[8]);
    bb_v3 h = v3_cross(rd, e2);
    float a = v3_dot(e1, h);
    if (fabsf(a) < 1.0e-10f) return 0;
    float f = 1.0f / a;
    bb_v3 s = v3_sub(ro, p0);
    float u = f * v3_dot(s, h);
    if (u < 0.0f || u > 1.0f) return 0;
    bb_v3 q = v3_cross(s, e1);
    float v = f * v3_dot(rd, q);
    if (v < 0.0f || u + v > 1.0f) return 0;
    float t = f * v3_dot(e2, q);
    if (t > 1.0e-4f && t < tmax) {
        *out_t = t;
        *out_u = u;
        *out_v = v;
        return 1;
    }
    return 0;
}

static int bb_trace_closest(const bb_pt_job *job, bb_v3 ro, bb_v3 rd, float tmax, bb_hit *hit) {
    hit->t = tmax;
    hit->tri_idx = -1;
    hit->is_floor = 0;

    if (job->node_count > 0 && job->tri_count > 0) {
        bb_v3 inv_d = v3(
            fabsf(rd.x) > 1.0e-9f ? 1.0f / rd.x : 1.0e9f,
            fabsf(rd.y) > 1.0e-9f ? 1.0f / rd.y : 1.0e9f,
            fabsf(rd.z) > 1.0e-9f ? 1.0f / rd.z : 1.0e9f
        );
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int32_t ni = stack[--sp];
            if (ni < 0 || (size_t)ni >= job->node_count) continue;
            const float *nd = job->nodes + (size_t)ni * BB_PT_NODE_FLOATS;
            bb_v3 bmin = v3(nd[0], nd[1], nd[2]);
            bb_v3 bmax = v3(nd[4], nd[5], nd[6]);
            if (!bb_ray_aabb(ro, inv_d, bmin, bmax, hit->t)) continue;
            int32_t lf = bb_i32_from_f32(nd[3]);
            int32_t rc = bb_i32_from_f32(nd[7]);
            if (rc > 0) {
                int32_t end = lf + rc;
                for (int32_t ti = lf; ti < end && (size_t)ti < job->tri_count; ++ti) {
                    const float *tri = job->tris + (size_t)ti * BB_PT_TRI_FLOATS;
                    float tt, uu, vv;
                    if (bb_ray_tri(ro, rd, tri, hit->t, &tt, &uu, &vv)) {
                        hit->t = tt;
                        hit->u = uu;
                        hit->v = vv;
                        hit->tri_idx = ti;
                    }
                }
            } else {
                int32_t right = bb_decode_right_child(rc);
                if (lf >= 0 && (size_t)lf < job->node_count && right >= 0 && (size_t)right < job->node_count) {
                    const float *nl = job->nodes + (size_t)lf * BB_PT_NODE_FLOATS;
                    const float *nr = job->nodes + (size_t)right * BB_PT_NODE_FLOATS;
                    float tl = 0.0f, tr = 0.0f;
                    int hl = bb_ray_aabb_t(ro, inv_d, v3(nl[0], nl[1], nl[2]), v3(nl[4], nl[5], nl[6]), hit->t, &tl);
                    int hr = bb_ray_aabb_t(ro, inv_d, v3(nr[0], nr[1], nr[2]), v3(nr[4], nr[5], nr[6]), hit->t, &tr);
                    if (hl && hr) {
                        if (tl < tr) {
                            if (sp + 2 < 64) { stack[sp++] = right; stack[sp++] = lf; }
                        } else {
                            if (sp + 2 < 64) { stack[sp++] = lf; stack[sp++] = right; }
                        }
                    } else if (hl) {
                        if (sp + 1 < 64) stack[sp++] = lf;
                    } else if (hr) {
                        if (sp + 1 < 64) stack[sp++] = right;
                    }
                } else {
                    if (right >= 0 && (size_t)right < job->node_count && sp + 1 < 64) stack[sp++] = right;
                    if (lf >= 0 && (size_t)lf < job->node_count && sp + 1 < 64) stack[sp++] = lf;
                }
            }
        }
    }

    if (job->flags & BB_PT_FLAG_FLOOR) {
        float floor_y = job->params[13];
        if (fabsf(rd.y) > 1.0e-6f) {
            float tf = (floor_y - ro.y) / rd.y;
            if (tf > 1.0e-4f && tf < hit->t) {
                bb_v3 fp = v3_add(ro, v3_scale(rd, tf));
                float r2 = fp.x * fp.x + fp.z * fp.z;
                if (r2 < 10000.0f) {
                    hit->t = tf;
                    hit->tri_idx = -1;
                    hit->is_floor = 1;
                    hit->pos = fp;
                    hit->nrm = v3(0.0f, 1.0f, 0.0f);
                    hit->uv_x = 0.0f;
                    hit->uv_y = 0.0f;
                }
            }
        }
    }

    if (hit->tri_idx >= 0) {
        const float *tri = job->tris + (size_t)hit->tri_idx * BB_PT_TRI_FLOATS;
        float w = 1.0f - hit->u - hit->v;
        hit->pos = v3_add(ro, v3_scale(rd, hit->t));
        bb_v3 n0 = v3(tri[9], tri[10], tri[11]);
        bb_v3 n1 = v3(tri[12], tri[13], tri[14]);
        bb_v3 n2 = v3(tri[15], tri[16], tri[17]);
        bb_v3 n = v3_add(v3_add(v3_scale(n0, w), v3_scale(n1, hit->u)), v3_scale(n2, hit->v));
        if (v3_dot(n, n) < 1.0e-8f) {
            n = v3_cross(v3(tri[3], tri[4], tri[5]), v3(tri[6], tri[7], tri[8]));
        }
        hit->nrm = v3_norm(n);
        if (v3_dot(hit->nrm, rd) > 0.0f) hit->nrm = v3_scale(hit->nrm, -1.0f);
        hit->uv_x = tri[18] * w + tri[20] * hit->u + tri[22] * hit->v;
        hit->uv_y = tri[19] * w + tri[21] * hit->u + tri[23] * hit->v;
        return 1;
    }
    return hit->is_floor;
}

static int bb_trace_occluded(const bb_pt_job *job, bb_v3 ro, bb_v3 rd, float tmax) {
    bb_hit h;
    if (job->node_count == 0 || job->tri_count == 0) return 0;
    bb_v3 inv_d = v3(
        fabsf(rd.x) > 1.0e-9f ? 1.0f / rd.x : 1.0e9f,
        fabsf(rd.y) > 1.0e-9f ? 1.0f / rd.y : 1.0e9f,
        fabsf(rd.z) > 1.0e-9f ? 1.0f / rd.z : 1.0e9f
    );
    int32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;
    h.t = tmax;
    while (sp > 0) {
        int32_t ni = stack[--sp];
        if (ni < 0 || (size_t)ni >= job->node_count) continue;
        const float *nd = job->nodes + (size_t)ni * BB_PT_NODE_FLOATS;
        if (!bb_ray_aabb(ro, inv_d, v3(nd[0], nd[1], nd[2]), v3(nd[4], nd[5], nd[6]), h.t)) continue;
        int32_t lf = bb_i32_from_f32(nd[3]);
        int32_t rc = bb_i32_from_f32(nd[7]);
        if (rc > 0) {
            int32_t end = lf + rc;
            for (int32_t ti = lf; ti < end && (size_t)ti < job->tri_count; ++ti) {
                float tt, uu, vv;
                if (bb_ray_tri(ro, rd, job->tris + (size_t)ti * BB_PT_TRI_FLOATS, tmax, &tt, &uu, &vv)) {
                    return 1;
                }
            }
        } else {
            int32_t right = bb_decode_right_child(rc);
            if (right >= 0 && (size_t)right < job->node_count && sp + 1 < 64) stack[sp++] = right;
            if (lf >= 0 && (size_t)lf < job->node_count && sp + 1 < 64) stack[sp++] = lf;
        }
    }
    return 0;
}

static bb_v3 bb_trace_shadow_transmittance(const bb_pt_job *job, bb_v3 ro, bb_v3 rd, float tmax) {
    if (job->node_count == 0 || job->tri_count == 0) return v3(1.0f, 1.0f, 1.0f);
    bb_v3 trans = v3(1.0f, 1.0f, 1.0f);
    bb_v3 cur_o = ro;
    float rem_t = tmax;
    const float eps = 1.0e-3f;
    bb_pt_job no_floor_job = *job;
    no_floor_job.flags &= ~BB_PT_FLAG_FLOOR;
    for (uint32_t skip = 0u; skip < 16u && rem_t > 1.0e-4f; ++skip) {
        bb_hit h;
        memset(&h, 0, sizeof(h));
        if (!bb_trace_closest(&no_floor_job, cur_o, rd, rem_t, &h) || h.tri_idx < 0) {
            return trans;
        }
        int32_t mi = job->tri_mats ? job->tri_mats[h.tri_idx] : -1;
        if (mi < 0 || (size_t)mi >= job->mat_count || !job->mats) {
            return v3(0.0f, 0.0f, 0.0f);
        }
        const float *m = job->mats + (size_t)mi * BB_PT_MAT_FLOATS;
        int alpha_mode = (int)(m[12] + 0.5f);
        float alpha_cutoff = clampf(m[13], 0.0f, 1.0f);
        float transmission = clampf(m[14], 0.0f, 1.0f);
        if (alpha_mode == 0 && transmission <= 0.01f) {
            return v3(0.0f, 0.0f, 0.0f);
        }
        bb_v3 base = v3(m[0], m[1], m[2]);
        float base_alpha = clampf(m[3], 0.0f, 1.0f);
        float tex_alpha = 1.0f;
        int32_t albedo_tex = -1;
        int32_t rough_tex = -1;
        bb_unpack_mat_tex_indices(m[11], &albedo_tex, &rough_tex);
        if (job->tex_count > 0u && albedo_tex >= 0) {
            bb_v4 tcol = bb_sample_tex_bilinear_rgba(job, albedo_tex, h.uv_x, h.uv_y, 0);
            base = v3_mul(base, v3(tcol.x, tcol.y, tcol.z));
            tex_alpha = tcol.w;
        }
        float eff_alpha = clampf(base_alpha * tex_alpha, 0.0f, 1.0f);
        if (alpha_mode == 1) {
            if (eff_alpha >= alpha_cutoff) {
                return v3(0.0f, 0.0f, 0.0f);
            }
        } else {
            int is_tr = (transmission > 0.01f);
            float eff_opacity = is_tr ? ((1.0f - transmission) * eff_alpha) : eff_alpha;
            float pass = clampf(1.0f - eff_opacity, 0.0f, 1.0f);
            if (pass <= 0.005f) {
                return v3(0.0f, 0.0f, 0.0f);
            }
            float t_amt = is_tr ? (1.0f - transmission) : eff_alpha;
            bb_v3 tint = v3(lerpf(1.0f, base.x, t_amt), lerpf(1.0f, base.y, t_amt), lerpf(1.0f, base.z, t_amt));
            trans = v3_mul(trans, v3_scale(tint, pass));
            if (fmaxf(trans.x, fmaxf(trans.y, trans.z)) < 0.01f) {
                return v3(0.0f, 0.0f, 0.0f);
            }
        }
        float adv = h.t + eps;
        cur_o = v3_add(cur_o, v3_scale(rd, adv));
        rem_t -= adv;
    }
    return trans;
}

typedef struct {
    bb_v3 albedo;
    bb_v3 normal;
    bb_v3 world_pos;
    float depth;
    float valid;
} bb_primary_aov;

static bb_v3 bb_trace_ray(
    const bb_pt_job *job,
    bb_v3 ro,
    bb_v3 rd,
    uint32_t *rng,
    float *out_alpha,
    bb_primary_aov *out_aov
) {
    bb_v3 radiance = v3(0.0f, 0.0f, 0.0f);
    bb_v3 throughput = v3(1.0f, 1.0f, 1.0f);
    float exposure = job->params[7];
    if (exposure <= 0.0f) exposure = 1.0f;
    uint32_t max_bounces = job->bounces == 0u ? 1u : job->bounces;
    if (max_bounces > 8u) max_bounces = 8u;
    int transparent = (job->flags & BB_PT_FLAG_TRANSPARENT) != 0u;
    *out_alpha = 1.0f;
    if (out_aov) {
        out_aov->albedo = v3(0.0f, 0.0f, 0.0f);
        out_aov->normal = v3(0.0f, 0.0f, 0.0f);
        out_aov->world_pos = v3(0.0f, 0.0f, 0.0f);
        out_aov->depth = 1.0e20f;
        out_aov->valid = 0.0f;
    }

    uint32_t bounce = 0u;
    uint32_t alpha_skips = 0u;
    float glass_alpha_acc = 0.0f;
    while (bounce < max_bounces) {
        bb_hit hit;
        memset(&hit, 0, sizeof(hit));
        int did_hit = bb_trace_closest(job, ro, rd, 1.0e20f, &hit);

        // Optional homogeneous volumetric spotlight cone/beam scattering on primary ray.
        if (bounce == 0u && alpha_skips == 0u) {
            float vol_density = job->params[30];
            if (vol_density > 1.0e-5f && job->light_count > 0u && job->lights) {
                float t_march_end = did_hit ? fminf(hit.t, 40.0f) : 40.0f;
                const uint32_t VOL_STEPS = 8u;
                float dt = t_march_end / (float)VOL_STEPS;
                float g = 0.55f;
                float g2 = g * g;
                float jitter = bb_rng_f32(rng);
                for (uint32_t vs = 0u; vs < VOL_STEPS; ++vs) {
                    float t_s = ((float)vs + jitter) * dt;
                    bb_v3 vp = v3_add(ro, v3_scale(rd, t_s));
                    float trans = expf(-vol_density * t_s);
                    for (size_t li = 0u; li < job->light_count; ++li) {
                        const float *l = job->lights + li * BB_PT_LIGHT_FLOATS;
                        float spot_outer = l[18];
                        float spot_inner = l[19];
                        if (spot_outer <= 0.0f && spot_inner <= 0.0f) continue;
                        bb_v3 lpos = v3(l[0], l[1], l[2]);
                        bb_v3 ldir = v3(l[4], l[5], l[6]);
                        float intensity = l[11];
                        bb_v3 lcol = v3(l[15], l[16], l[17]);
                        bb_v3 to_l = v3_sub(lpos, vp);
                        float d2 = v3_dot(to_l, to_l);
                        if (d2 < 1.0e-4f) continue;
                        float dist = sqrtf(d2);
                        bb_v3 wi = v3_scale(to_l, 1.0f / dist);
                        float cos_theta = -v3_dot(ldir, wi);
                        if (cos_theta <= spot_outer) continue;
                        float span = fmaxf(spot_inner - spot_outer, 1.0e-4f);
                        float st = clampf((cos_theta - spot_outer) / span, 0.0f, 1.0f);
                        float cone = st * st * (3.0f - 2.0f * st);
                        bb_v3 vsh = bb_trace_shadow_transmittance(job, vp, wi, dist - 0.004f);
                        if (vsh.x > 0.005f || vsh.y > 0.005f || vsh.z > 0.005f) {
                            float cos_ph = v3_dot(rd, v3_scale(wi, -1.0f));
                            float denom = fmaxf(1.0f + g2 - 2.0f * g * cos_ph, 1.0e-3f);
                            float phase = (1.0f - g2) / (4.0f * BB_PI * denom * sqrtf(denom));
                            float w_s = (intensity * cone * phase * vol_density * trans * dt) / fmaxf(d2, 0.25f);
                            radiance = v3_add(radiance, v3_scale(v3_mul(lcol, vsh), w_s));
                        }
                    }
                }
                throughput = v3_scale(throughput, expf(-vol_density * t_march_end));
            }
        }

        if (!did_hit) {
            if (bounce == 0 && transparent) {
                if (glass_alpha_acc > 0.005f) {
                    *out_alpha = clampf(glass_alpha_acc, 0.0f, 1.0f);
                    radiance = v3_add(radiance, v3_mul(throughput, bb_eval_env(job, rd)));
                    return v3_scale(radiance, exposure);
                }
                if (v3_dot(radiance, radiance) <= 1.0e-8f) {
                    *out_alpha = 0.0f;
                    return v3(0.0f, 0.0f, 0.0f);
                }
                return v3_scale(radiance, exposure);
            }
            radiance = v3_add(radiance, v3_mul(throughput, bb_eval_env(job, rd)));
            break;
        }

        bb_v3 base = v3(0.76f, 0.78f, 0.82f);
        float opacity = 1.0f;
        float tex_alpha = 1.0f;
        float metallic = 0.08f;
        float roughness = 0.42f;
        float coat_weight = 0.0f;
        float coat_roughness = 0.08f;
        bb_v3 emissive = v3(0.0f, 0.0f, 0.0f);
        int alpha_mode = 0;
        float alpha_cutoff = 0.5f;
        float transmission = 0.0f;
        float ior = 1.5f;

        if (hit.is_floor) {
            base = v3(0.11f, 0.12f, 0.15f);
            metallic = 0.0f;
            roughness = clampf(job->params[14], 0.04f, 1.0f);
            float refl = clampf(job->params[15], 0.0f, 1.0f);
            if (refl > 0.01f) metallic = refl * 0.65f;
        } else {
            int32_t mi = job->tri_mats ? job->tri_mats[hit.tri_idx] : -1;
            if (mi >= 0 && (size_t)mi < job->mat_count && job->mats) {
                const float *m = job->mats + (size_t)mi * BB_PT_MAT_FLOATS;
                base = v3(m[0], m[1], m[2]);
                opacity = clampf(m[3], 0.0f, 1.0f);
                metallic = clampf(m[4], 0.0f, 1.0f);
                roughness = clampf(m[5], 0.04f, 1.0f);
                coat_weight = clampf(m[6], 0.0f, 1.0f);
                coat_roughness = clampf(m[7], 0.04f, 1.0f);
                emissive = v3(m[8], m[9], m[10]);
                alpha_mode = (int)(m[12] + 0.5f);
                alpha_cutoff = clampf(m[13], 0.0f, 1.0f);
                transmission = clampf(m[14], 0.0f, 1.0f);
                ior = clampf(m[15] > 0.0f ? m[15] : 1.5f, 1.0f, 4.0f);
                int32_t albedo_tex = -1;
                int32_t rough_tex = -1;
                bb_unpack_mat_tex_indices(m[11], &albedo_tex, &rough_tex);
                if (job->tex_count > 0u) {
                    if (albedo_tex >= 0) {
                        bb_v4 tcol = bb_sample_tex_bilinear_rgba(job, albedo_tex, hit.uv_x, hit.uv_y, 0);
                        base = v3_mul(base, v3(tcol.x, tcol.y, tcol.z));
                        tex_alpha = tcol.w;
                    }
                    if (rough_tex >= 0) {
                        bb_v3 rsamp = bb_sample_tex_bilinear(job, rough_tex, hit.uv_x, hit.uv_y, 1);
                        roughness = clampf(roughness * rsamp.y, 0.04f, 1.0f);
                    }
                }
            }
        }

        float eff_alpha = clampf(opacity * tex_alpha, 0.0f, 1.0f);
        if (!hit.is_floor && alpha_mode == 1 && eff_alpha < alpha_cutoff && alpha_skips < 16u) {
            ro = v3_add(hit.pos, v3_scale(rd, 0.002f));
            alpha_skips++;
            continue;
        }

        int is_transmissive = (!hit.is_floor && transmission > 0.01f);
        int is_blend_partial = (!hit.is_floor && alpha_mode == 2 && eff_alpha < 0.99f);
        if ((is_transmissive || is_blend_partial) && alpha_skips < 16u) {
            if (!is_transmissive && eff_alpha < 0.02f) {
                ro = v3_add(hit.pos, v3_scale(rd, 0.002f));
                alpha_skips++;
                continue;
            }
            int is_glass = is_transmissive || (roughness < 0.45f && metallic < 0.25f);
            if (!is_glass) {
                if (bb_rng_f32(rng) > eff_alpha) {
                    ro = v3_add(hit.pos, v3_scale(rd, 0.002f));
                    alpha_skips++;
                    continue;
                }
            } else {
                radiance = v3_add(radiance, v3_mul(throughput, emissive));
                float f0_s = (ior - 1.0f) / (ior + 1.0f);
                float f0_d = f0_s * f0_s;
                float cos_t = clampf(fabsf(v3_dot(hit.nrm, rd)), 0.0f, 1.0f);
                float fres = f0_d + (1.0f - f0_d) * powf(fmaxf(1.0f - cos_t, 0.0f), 5.0f);
                if (!is_transmissive && eff_alpha < 0.06f) {
                    fres *= clampf((eff_alpha - 0.02f) / 0.04f, 0.0f, 1.0f);
                }
                float trans_clear = is_transmissive ? transmission : clampf(1.0f - eff_alpha, 0.0f, 1.0f);
                if (bounce == 0u) {
                    glass_alpha_acc = fmaxf(glass_alpha_acc, fmaxf(fres, 1.0f - trans_clear));
                }
                if (bb_rng_f32(rng) < fres) {
                    float r_eff = clampf(roughness, 0.02f, 0.65f);
                    bb_v3 h = bb_sample_ggx_half(hit.nrm, r_eff * r_eff, bb_rng_f32(rng), bb_rng_f32(rng));
                    bb_v3 refl = v3_sub(rd, v3_scale(h, 2.0f * v3_dot(rd, h)));
                    if (v3_dot(refl, hit.nrm) <= 0.0f) {
                        refl = v3_sub(rd, v3_scale(hit.nrm, 2.0f * v3_dot(rd, hit.nrm)));
                    }
                    ro = v3_add(hit.pos, v3_scale(hit.nrm, 0.002f));
                    rd = v3_norm(refl);
                    bounce++;
                    continue;
                } else {
                    float tint_amt = 1.0f - trans_clear;
                    bb_v3 tint = v3(lerpf(1.0f, base.x, tint_amt), lerpf(1.0f, base.y, tint_amt), lerpf(1.0f, base.z, tint_amt));
                    throughput = v3_mul(throughput, tint);
                    ro = v3_add(hit.pos, v3_scale(rd, 0.002f));
                    alpha_skips++;
                    continue;
                }
            }
        }

        if (bounce == 0u && out_aov) {
            out_aov->albedo = base;
            out_aov->normal = hit.nrm;
            out_aov->world_pos = hit.pos;
            out_aov->depth = hit.t;
            out_aov->valid = 1.0f;
        }

        radiance = v3_add(radiance, v3_mul(throughput, emissive));

        bb_v3 n = hit.nrm;
        bb_v3 v = v3_scale(rd, -1.0f);
        float ndotv = clampf(v3_dot(n, v), 0.001f, 1.0f);
        bb_v3 f0 = v3(lerpf(0.04f, base.x, metallic), lerpf(0.04f, base.y, metallic), lerpf(0.04f, base.z, metallic));

        // Direct lighting (NEE) from rectangular area lights, point lights, and spot lights.
        // Mirrors the Metal kernel exactly: evaluate all lights for <= 2 lights, otherwise
        // unbiased stratified stochastic selection (2 distinct lights on bounce 0, 1 on bounce > 0).
        if (job->light_count > 0u && job->lights) {
            uint32_t lc = (uint32_t)job->light_count;
            uint32_t n_pick = lc;
            uint32_t lbase = 0u;
            uint32_t lstride = 1u;
            float light_weight = 1.0f;
            if (lc > 2u) {
                n_pick = (bounce == 0u) ? 2u : 1u;
                uint32_t ridx = (uint32_t)(bb_rng_f32(rng) * (float)lc);
                lbase = (ridx < lc) ? ridx : (lc - 1u);
                lstride = lc / n_pick;
                light_weight = (float)lc / (float)n_pick;
            }
            for (uint32_t ki = 0u; ki < n_pick; ++ki) {
                uint32_t li = lbase + ki * lstride;
                if (li >= lc) li -= lc;
                const float *l = job->lights + (size_t)li * BB_PT_LIGHT_FLOATS;
                bb_v3 lpos = v3(l[0], l[1], l[2]);
                float hw = l[3];
                bb_v3 ldir = v3(l[4], l[5], l[6]);
                float hh = l[7];
                bb_v3 lu = v3(l[8], l[9], l[10]);
                float intensity = l[11];
                bb_v3 lv = v3(l[12], l[13], l[14]);
                bb_v3 lcol = v3(l[15], l[16], l[17]);

                int is_area = (hw > 1.0e-5f && hh > 1.0e-5f);
                bb_v3 sp = lpos;
                if (is_area) {
                    float su = (bb_rng_f32(rng) * 2.0f - 1.0f) * hw;
                    float sv = (bb_rng_f32(rng) * 2.0f - 1.0f) * hh;
                    sp = v3_add(lpos, v3_add(v3_scale(lu, su), v3_scale(lv, sv)));
                }
                bb_v3 to_l = v3_sub(sp, hit.pos);
                float dist2 = v3_dot(to_l, to_l);
                if (dist2 < 1.0e-5f) continue;
                float dist = sqrtf(dist2);
                bb_v3 wi = v3_scale(to_l, 1.0f / dist);
                float ndotl = v3_dot(n, wi);
                if (ndotl <= 0.0f) continue;

                float spot_outer = l[18];
                float spot_inner = l[19];
                float spot_atten = 1.0f;
                if (spot_outer > 0.0f || spot_inner > 0.0f) {
                    float cos_theta = -v3_dot(ldir, wi);
                    if (cos_theta <= spot_outer) continue;
                    float span = fmaxf(spot_inner - spot_outer, 1.0e-4f);
                    float st = clampf((cos_theta - spot_outer) / span, 0.0f, 1.0f);
                    spot_atten = st * st * (3.0f - 2.0f * st);
                }

                float geom = 0.0f;
                if (is_area) {
                    float lcos = fmaxf(0.0f, -v3_dot(ldir, wi));
                    if (lcos <= 0.0f) continue;
                    float area = fmaxf(4.0f * hw * hh, 0.01f);
                    geom = (ndotl * lcos * area * spot_atten) / dist2;
                } else {
                    geom = (ndotl * spot_atten) / dist2;
                }

                bb_v3 shadow_o = v3_add(hit.pos, v3_scale(n, 0.002f));
                bb_v3 sh_trans = bb_trace_shadow_transmittance(job, shadow_o, wi, dist - 0.004f);
                if (sh_trans.x > 0.005f || sh_trans.y > 0.005f || sh_trans.z > 0.005f) {
                    float a = roughness * roughness;
                    float a2 = a * a;
                    bb_v3 h = v3_norm(v3_add(v, wi));
                    float ndoth = clampf(v3_dot(n, h), 0.0f, 1.0f);
                    float vdoth = clampf(v3_dot(v, h), 0.0f, 1.0f);
                    float dd = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
                    float D = a2 / (BB_PI * dd * dd + 1.0e-7f);
                    float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
                    float G = (ndotv / (ndotv * (1.0f - k) + k)) * (ndotl / (ndotl * (1.0f - k) + k + 1.0e-7f));
                    float fr = powf(fmaxf(1.0f - vdoth, 0.0f), 5.0f);
                    bb_v3 F = v3(f0.x + (1.0f - f0.x) * fr, f0.y + (1.0f - f0.y) * fr, f0.z + (1.0f - f0.z) * fr);
                    bb_v3 spec = v3_scale(F, (D * G) / (4.0f * ndotv * ndotl + 1.0e-5f));
                    if (coat_weight > 0.001f) {
                        float cr = clampf(coat_roughness, 0.04f, 1.0f);
                        float ca = cr * cr;
                        float ca2 = ca * ca;
                        float cdd = ndoth * ndoth * (ca2 - 1.0f) + 1.0f;
                        float cD = ca2 / (BB_PI * cdd * cdd + 1.0e-7f);
                        float ck = (cr + 1.0f) * (cr + 1.0f) * 0.125f;
                        float cG = (ndotv / (ndotv * (1.0f - ck) + ck)) * (ndotl / (ndotl * (1.0f - ck) + ck + 1.0e-7f));
                        float cF = 0.04f + 0.96f * fr;
                        float cs = coat_weight * cF * (cD * cG) / (4.0f * ndotv * ndotl + 1.0e-5f);
                        spec = v3_add(spec, v3(cs, cs, cs));
                    }
                    bb_v3 diff = v3_scale(base, (1.0f - metallic) / BB_PI);
                    bb_v3 contrib = v3_mul(v3_mul(v3_scale(lcol, intensity * geom * light_weight), sh_trans), v3_add(diff, spec));
                    radiance = v3_add(radiance, v3_mul(throughput, contrib));
                }
            }
        }

        // Fallback soft directional key when no explicit area lights were provided
        if (job->light_count == 0) {
            bb_v3 kdir = v3_norm(v3(0.55f + (bb_rng_f32(rng) - 0.5f) * 0.16f,
                                    0.78f + (bb_rng_f32(rng) - 0.5f) * 0.16f,
                                    0.42f + (bb_rng_f32(rng) - 0.5f) * 0.16f));
            float ndotl = v3_dot(n, kdir);
            if (ndotl > 0.0f) {
                bb_v3 shadow_o = v3_add(hit.pos, v3_scale(n, 0.002f));
                bb_v3 sh_trans = bb_trace_shadow_transmittance(job, shadow_o, kdir, 1.0e20f);
                if (sh_trans.x > 0.005f || sh_trans.y > 0.005f || sh_trans.z > 0.005f) {
                    bb_v3 diff = v3_scale(base, (1.0f - metallic) / BB_PI);
                    float a = roughness * roughness;
                    float a2 = a * a;
                    bb_v3 h = v3_norm(v3_add(v, kdir));
                    float ndoth = clampf(v3_dot(n, h), 0.0f, 1.0f);
                    float dd = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
                    float D = a2 / (BB_PI * dd * dd + 1.0e-7f);
                    float spec_s = D * 0.25f;
                    bb_v3 spec = v3_scale(f0, spec_s);
                    if (coat_weight > 0.001f) {
                        float ca = coat_roughness * coat_roughness;
                        float ca2 = ca * ca;
                        float cdd = ndoth * ndoth * (ca2 - 1.0f) + 1.0f;
                        float cD = ca2 / (BB_PI * cdd * cdd + 1.0e-7f);
                        float cs = coat_weight * 0.04f * cD * 0.25f;
                        spec = v3_add(spec, v3(cs, cs, cs));
                    }
                    bb_v3 kcol = v3_mul(v3(2.8f, 2.66f, 2.48f), sh_trans);
                    radiance = v3_add(radiance, v3_mul(throughput, v3_mul(kcol, v3_scale(v3_add(diff, spec), ndotl))));
                }
            }
        }

        // Next bounce importance sampling (GGX specular vs cosine diffuse)
        float fres_v = powf(1.0f - ndotv, 5.0f);
        float avg_f = (f0.x + f0.y + f0.z) * (1.0f / 3.0f);
        float spec_prob = clampf(avg_f + (1.0f - avg_f) * fres_v, 0.10f, 0.90f);
        if (metallic > 0.5f) spec_prob = clampf(spec_prob + 0.25f * metallic, 0.15f, 0.95f);

        float pick = bb_rng_f32(rng);
        bb_v3 next_rd;
        if (pick < spec_prob) {
            float alpha = fmaxf(roughness * roughness, 0.002f);
            bb_v3 h = bb_sample_ggx_half(n, alpha, bb_rng_f32(rng), bb_rng_f32(rng));
            next_rd = v3_sub(rd, v3_scale(h, 2.0f * v3_dot(rd, h)));
            if (v3_dot(next_rd, n) <= 0.0f) break;
            float fr = powf(1.0f - clampf(v3_dot(v, h), 0.0f, 1.0f), 5.0f);
            bb_v3 F = v3(f0.x + (1.0f - f0.x) * fr, f0.y + (1.0f - f0.y) * fr, f0.z + (1.0f - f0.z) * fr);
            throughput = v3_mul(throughput, v3_scale(F, 1.0f / spec_prob));
        } else {
            next_rd = bb_sample_cos_hemi(n, bb_rng_f32(rng), bb_rng_f32(rng));
            throughput = v3_mul(throughput, v3_scale(base, (1.0f - metallic) / (1.0f - spec_prob)));
        }

        // Russian roulette after bounce 2
        if (bounce >= 2u) {
            float p = clampf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.05f, 0.95f);
            if (bb_rng_f32(rng) > p) break;
            throughput = v3_scale(throughput, 1.0f / p);
        }

        ro = v3_add(hit.pos, v3_scale(n, 0.002f));
        rd = v3_norm(next_rd);
        bounce++;
    }

    return v3_scale(radiance, exposure);
}

typedef struct {
    const bb_pt_job *job;
    float *hdr; // w * h * 4 (r,g,b,a)
    float *aov_albedo;    // optional w * h * 4 (rgb, valid)
    float *aov_normal;    // optional w * h * 4 (nrm, depth)
    float *aov_world_pos; // optional w * h * 4 (pos, valid)
    bb_v3 cam_eye;
    bb_v3 cam_fwd;
    bb_v3 cam_right;
    bb_v3 cam_up;
    float tan_half_fov;
    float aspect;
    float aperture;
    float focus_dist;
} bb_pt_ctx;

static void bb_pt_tile_worker(uint32_t tx, uint32_t ty, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, void *vctx) {
    (void)tx;
    (void)ty;
    bb_pt_ctx *c = (bb_pt_ctx *)vctx;
    const bb_pt_job *job = c->job;
    uint32_t w = job->width;
    uint32_t h = job->height;
    uint32_t spp = job->samples == 0u ? 1u : job->samples;
    float inv_spp = 1.0f / (float)spp;
    int write_aov = (c->aov_albedo != NULL && c->aov_normal != NULL && c->aov_world_pos != NULL);

    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            uint32_t rng = bb_hash_u32(x * 1973u ^ y * 9277u ^ job->seed * 26699u ^ 0x9e3779b9u);
            bb_v3 acc = v3(0.0f, 0.0f, 0.0f);
            float alpha_acc = 0.0f;
            bb_v3 alb_acc = v3(0.0f, 0.0f, 0.0f);
            bb_v3 nrm_acc = v3(0.0f, 0.0f, 0.0f);
            bb_v3 pos_acc = v3(0.0f, 0.0f, 0.0f);
            float depth_acc = 0.0f;
            float hit_count = 0.0f;
            for (uint32_t s = 0; s < spp; ++s) {
                float jx = bb_rng_f32(&rng);
                float jy = bb_rng_f32(&rng);
                float ndc_x = (((float)x + jx) / (float)w) * 2.0f - 1.0f;
                float ndc_y = 1.0f - (((float)y + jy) / (float)h) * 2.0f;
                bb_v3 ray_o = c->cam_eye;
                bb_v3 rd = v3_norm(v3_add(
                    c->cam_fwd,
                    v3_add(
                        v3_scale(c->cam_right, ndc_x * c->aspect * c->tan_half_fov),
                        v3_scale(c->cam_up, ndc_y * c->tan_half_fov)
                    )
                ));
                if (c->aperture > 1.0e-6f) {
                    float r1 = bb_rng_f32(&rng);
                    float r2 = bb_rng_f32(&rng);
                    float lr = sqrtf(r1) * c->aperture;
                    float lphi = BB_TAU * r2;
                    bb_v3 lens_off = v3_add(
                        v3_scale(c->cam_right, cosf(lphi) * lr),
                        v3_scale(c->cam_up, sinf(lphi) * lr)
                    );
                    float t_focus = c->focus_dist / fmaxf(v3_dot(rd, c->cam_fwd), 1.0e-4f);
                    bb_v3 focus_pt = v3_add(c->cam_eye, v3_scale(rd, t_focus));
                    ray_o = v3_add(c->cam_eye, lens_off);
                    rd = v3_norm(v3_sub(focus_pt, ray_o));
                }
                float a = 1.0f;
                bb_primary_aov aov;
                bb_v3 col = bb_trace_ray(job, ray_o, rd, &rng, &a, write_aov ? &aov : NULL);
                // Firefly clamp
                col.x = fminf(col.x, 16.0f);
                col.y = fminf(col.y, 16.0f);
                col.z = fminf(col.z, 16.0f);
                acc = v3_add(acc, col);
                alpha_acc += a;
                if (write_aov && aov.valid > 0.5f) {
                    alb_acc = v3_add(alb_acc, aov.albedo);
                    nrm_acc = v3_add(nrm_acc, aov.normal);
                    pos_acc = v3_add(pos_acc, aov.world_pos);
                    depth_acc += aov.depth;
                    hit_count += 1.0f;
                }
            }
            size_t pi = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            c->hdr[pi] = acc.x * inv_spp;
            c->hdr[pi + 1u] = acc.y * inv_spp;
            c->hdr[pi + 2u] = acc.z * inv_spp;
            c->hdr[pi + 3u] = clampf(alpha_acc * inv_spp, 0.0f, 1.0f);
            if (write_aov) {
                if (hit_count > 0.0f) {
                    float inv_h = 1.0f / hit_count;
                    bb_v3 nn = v3_norm(v3_scale(nrm_acc, inv_h));
                    c->aov_albedo[pi] = alb_acc.x * inv_h;
                    c->aov_albedo[pi + 1u] = alb_acc.y * inv_h;
                    c->aov_albedo[pi + 2u] = alb_acc.z * inv_h;
                    c->aov_albedo[pi + 3u] = 1.0f;
                    c->aov_normal[pi] = nn.x;
                    c->aov_normal[pi + 1u] = nn.y;
                    c->aov_normal[pi + 2u] = nn.z;
                    c->aov_normal[pi + 3u] = depth_acc * inv_h;
                    c->aov_world_pos[pi] = pos_acc.x * inv_h;
                    c->aov_world_pos[pi + 1u] = pos_acc.y * inv_h;
                    c->aov_world_pos[pi + 2u] = pos_acc.z * inv_h;
                    c->aov_world_pos[pi + 3u] = 1.0f;
                } else {
                    c->aov_albedo[pi] = 0.0f; c->aov_albedo[pi + 1u] = 0.0f;
                    c->aov_albedo[pi + 2u] = 0.0f; c->aov_albedo[pi + 3u] = 0.0f;
                    c->aov_normal[pi] = 0.0f; c->aov_normal[pi + 1u] = 0.0f;
                    c->aov_normal[pi + 2u] = 0.0f; c->aov_normal[pi + 3u] = 1.0e20f;
                    c->aov_world_pos[pi] = 0.0f; c->aov_world_pos[pi + 1u] = 0.0f;
                    c->aov_world_pos[pi + 2u] = 0.0f; c->aov_world_pos[pi + 3u] = 0.0f;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CPU SVGF Temporal Denoiser (mirrors Metal bb_svgf_* kernels)
// ---------------------------------------------------------------------------

typedef struct {
    float eye[3];
    float fov_deg;
    float fwd[3];
    float vp_r0[4];
    float vp_r1[4];
    float vp_r2[4];
} bb_cpu_svgf_cam;

typedef struct {
    int valid;
    uint32_t w;
    uint32_t h;
    size_t cap_floats;
    float *prev_hdr;
    float *prev_moments;
    float *prev_albedo;
    float *prev_normal;
    float *accum_hdr;
    float *accum_moments;
    float *ping;
    float *pong;
    bb_cpu_svgf_cam prev_cam;
} bb_cpu_svgf_state;

#if defined(_WIN32)
static SRWLOCK g_cpu_svgf_lock = SRWLOCK_INIT;
static void bb_cpu_svgf_lock(void) { AcquireSRWLockExclusive(&g_cpu_svgf_lock); }
static void bb_cpu_svgf_unlock(void) { ReleaseSRWLockExclusive(&g_cpu_svgf_lock); }
#else
static pthread_mutex_t g_cpu_svgf_mu = PTHREAD_MUTEX_INITIALIZER;
static void bb_cpu_svgf_lock(void) { pthread_mutex_lock(&g_cpu_svgf_mu); }
static void bb_cpu_svgf_unlock(void) { pthread_mutex_unlock(&g_cpu_svgf_mu); }
#endif

static bb_cpu_svgf_state g_cpu_svgf;

void bb_cpu_svgf_reset(void) {
    bb_cpu_svgf_lock();
    g_cpu_svgf.valid = 0;
    g_cpu_svgf.w = 0u;
    g_cpu_svgf.h = 0u;
    bb_cpu_svgf_unlock();
}

static inline float bb_cpu_luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

static int bb_cpu_svgf_ensure_locked(size_t npx) {
    size_t need = npx * 4u;
    if (g_cpu_svgf.cap_floats >= need && g_cpu_svgf.prev_hdr && g_cpu_svgf.pong) {
        return 0;
    }
    free(g_cpu_svgf.prev_hdr);
    free(g_cpu_svgf.prev_moments);
    free(g_cpu_svgf.prev_albedo);
    free(g_cpu_svgf.prev_normal);
    free(g_cpu_svgf.accum_hdr);
    free(g_cpu_svgf.accum_moments);
    free(g_cpu_svgf.ping);
    free(g_cpu_svgf.pong);
    memset(&g_cpu_svgf, 0, sizeof(g_cpu_svgf));

    g_cpu_svgf.prev_hdr      = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.prev_moments  = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.prev_albedo   = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.prev_normal   = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.accum_hdr     = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.accum_moments = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.ping          = (float *)calloc(need, sizeof(float));
    g_cpu_svgf.pong          = (float *)calloc(need, sizeof(float));
    if (!g_cpu_svgf.prev_hdr || !g_cpu_svgf.prev_moments || !g_cpu_svgf.prev_albedo ||
        !g_cpu_svgf.prev_normal || !g_cpu_svgf.accum_hdr || !g_cpu_svgf.accum_moments ||
        !g_cpu_svgf.ping || !g_cpu_svgf.pong) {
        return -1;
    }
    g_cpu_svgf.cap_floats = need;
    return 0;
}

static void bb_cpu_svgf_build_cam(bb_v3 eye, bb_v3 fwd, bb_v3 right, bb_v3 cup,
                                  float fov_deg, float aspect, float tan_half_fov, bb_cpu_svgf_cam *out) {
    float inv_x = 1.0f / fmaxf(aspect * tan_half_fov, 1.0e-5f);
    float inv_y = 1.0f / fmaxf(tan_half_fov, 1.0e-5f);
    out->eye[0] = eye.x; out->eye[1] = eye.y; out->eye[2] = eye.z;
    out->fov_deg = fov_deg;
    out->fwd[0] = fwd.x; out->fwd[1] = fwd.y; out->fwd[2] = fwd.z;
    out->vp_r0[0] = right.x * inv_x; out->vp_r0[1] = right.y * inv_x; out->vp_r0[2] = right.z * inv_x;
    out->vp_r0[3] = -v3_dot(right, eye) * inv_x;
    out->vp_r1[0] = cup.x * inv_y; out->vp_r1[1] = cup.y * inv_y; out->vp_r1[2] = cup.z * inv_y;
    out->vp_r1[3] = -v3_dot(cup, eye) * inv_y;
    out->vp_r2[0] = fwd.x; out->vp_r2[1] = fwd.y; out->vp_r2[2] = fwd.z;
    out->vp_r2[3] = -v3_dot(fwd, eye);
}

static int bb_cpu_svgf_is_teleport(const bb_cpu_svgf_cam *prev, const bb_cpu_svgf_cam *cur) {
    float dx = cur->eye[0] - prev->eye[0];
    float dy = cur->eye[1] - prev->eye[1];
    float dz = cur->eye[2] - prev->eye[2];
    if (dx * dx + dy * dy + dz * dz > 25.0f) return 1;
    float df = cur->fwd[0] * prev->fwd[0] + cur->fwd[1] * prev->fwd[1] + cur->fwd[2] * prev->fwd[2];
    if (df < 0.5f) return 1;
    if (fabsf(cur->fov_deg - prev->fov_deg) > 15.0f) return 1;
    return 0;
}

static int bb_cpu_env_disabled(const char *name) {
    const char *v = getenv(name);
    if (!v || v[0] == '\0') return 0;
#if defined(_WIN32)
    return (_stricmp(v, "0") == 0 || _stricmp(v, "false") == 0 ||
            _stricmp(v, "off") == 0 || _stricmp(v, "no") == 0);
#else
    return (strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 ||
            strcasecmp(v, "off") == 0 || strcasecmp(v, "no") == 0);
#endif
}

typedef struct {
    uint32_t w;
    uint32_t h;
    int reset;
    int step;
    const float *hdr;
    const float *aov_albedo;
    const float *aov_normal;
    const float *aov_world_pos;
    const float *prev_hdr;
    const float *prev_moments;
    const float *prev_albedo;
    const float *prev_normal;
    float *accum_hdr;
    float *accum_moments;
    float *src_cv;
    float *dst_cv;
    uint8_t *out_rgba;
    bb_cpu_svgf_cam prev_cam;
} bb_cpu_svgf_ctx;

static void bb_cpu_svgf_temporal_worker(uint32_t y0, uint32_t y1, void *vctx) {
    bb_cpu_svgf_ctx *c = (bb_cpu_svgf_ctx *)vctx;
    uint32_t w = c->w, h = c->h;
    const bb_cpu_svgf_cam *pc = &c->prev_cam;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t ci = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            float cr = c->hdr[ci], cg = c->hdr[ci + 1u], cb = c->hdr[ci + 2u], ca = c->hdr[ci + 3u];
            float clum = bb_cpu_luma(cr, cg, cb);
            float ar = c->aov_albedo[ci], ag = c->aov_albedo[ci + 1u], ab = c->aov_albedo[ci + 2u];
            float av = c->aov_albedo[ci + 3u];
            float nx_c = c->aov_normal[ci], ny_c = c->aov_normal[ci + 1u], nz_c = c->aov_normal[ci + 2u];
            float wx = c->aov_world_pos[ci], wy = c->aov_world_pos[ci + 1u], wz = c->aov_world_pos[ci + 2u];
            float wv = c->aov_world_pos[ci + 3u];

            if (av < 0.5f || wv < 0.5f) {
                c->accum_hdr[ci] = cr; c->accum_hdr[ci + 1u] = cg; c->accum_hdr[ci + 2u] = cb; c->accum_hdr[ci + 3u] = ca;
                c->accum_moments[ci] = clum; c->accum_moments[ci + 1u] = clum * clum;
                c->accum_moments[ci + 2u] = 1.0f; c->accum_moments[ci + 3u] = 0.0f;
                c->dst_cv[ci] = cr; c->dst_cv[ci + 1u] = cg; c->dst_cv[ci + 2u] = cb; c->dst_cv[ci + 3u] = 0.0f;
                continue;
            }

            float hr = 0.0f, hg = 0.0f, hb = 0.0f, hm1 = 0.0f, hm2 = 0.0f, hlen = 0.0f, wsum = 0.0f;
            if (!c->reset) {
                float cz = pc->vp_r2[0] * wx + pc->vp_r2[1] * wy + pc->vp_r2[2] * wz + pc->vp_r2[3];
                if (cz > 1.0e-4f) {
                    float ndc_x = (pc->vp_r0[0] * wx + pc->vp_r0[1] * wy + pc->vp_r0[2] * wz + pc->vp_r0[3]) / cz;
                    float ndc_y = (pc->vp_r1[0] * wx + pc->vp_r1[1] * wy + pc->vp_r1[2] * wz + pc->vp_r1[3]) / cz;
                    float uv_x = (ndc_x + 1.0f) * 0.5f;
                    float uv_y = (1.0f - ndc_y) * 0.5f;
                    if (uv_x >= 0.0f && uv_x <= 1.0f && uv_y >= 0.0f && uv_y <= 1.0f) {
                        float px = uv_x * (float)w - 0.5f;
                        float py = uv_y * (float)h - 0.5f;
                        int ix = (int)floorf(px), iy = (int)floorf(py);
                        float fx = px - (float)ix, fy = py - (float)iy;
                        float rdx = wx - pc->eye[0], rdy = wy - pc->eye[1], rdz = wz - pc->eye[2];
                        float reproj_dist = sqrtf(rdx * rdx + rdy * rdy + rdz * rdz);
                        float z_tol = fmaxf(0.10f * fmaxf(reproj_dist, 0.1f), 0.04f);
                        const int ox[4] = { 0, 1, 0, 1 };
                        const int oy[4] = { 0, 0, 1, 1 };
                        const float bw[4] = {
                            (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
                            (1.0f - fx) * fy,          fx * fy
                        };
                        for (int k = 0; k < 4; ++k) {
                            int qx = ix + ox[k], qy = iy + oy[k];
                            if (qx < 0 || qx >= (int)w || qy < 0 || qy >= (int)h) continue;
                            size_t qi = ((size_t)qy * (size_t)w + (size_t)qx) * 4u;
                            if (c->prev_albedo[qi + 3u] < 0.5f) continue;
                            float ndot = nx_c * c->prev_normal[qi] + ny_c * c->prev_normal[qi + 1u] + nz_c * c->prev_normal[qi + 2u];
                            if (ndot < 0.85f) continue;
                            if (fabsf(c->prev_normal[qi + 3u] - reproj_dist) > z_tol) continue;
                            float dar = ar - c->prev_albedo[qi];
                            float dag = ag - c->prev_albedo[qi + 1u];
                            float dab = ab - c->prev_albedo[qi + 2u];
                            if (dar * dar + dag * dag + dab * dab > 0.25f) continue;
                            float wt = bw[k];
                            if (wt <= 1.0e-5f) continue;
                            hr += c->prev_hdr[qi] * wt;
                            hg += c->prev_hdr[qi + 1u] * wt;
                            hb += c->prev_hdr[qi + 2u] * wt;
                            hm1 += c->prev_moments[qi] * wt;
                            hm2 += c->prev_moments[qi + 1u] * wt;
                            hlen += c->prev_moments[qi + 2u] * wt;
                            wsum += wt;
                        }
                    }
                }
            }

            float ocr = cr, ocg = cg, ocb = cb;
            float m1 = clum, m2 = clum * clum, nlen = 1.0f, var = 1.0f;
            if (wsum > 1.0e-4f) {
                float iw = 1.0f / wsum;
                hr *= iw; hg *= iw; hb *= iw; hm1 *= iw; hm2 *= iw;
                nlen = fminf(hlen * iw + 1.0f, 32.0f);
                float alpha = fmaxf(0.2f, 1.0f / nlen);
                ocr = lerpf(hr, cr, alpha);
                ocg = lerpf(hg, cg, alpha);
                ocb = lerpf(hb, cb, alpha);
                m1 = lerpf(hm1, clum, alpha);
                m2 = lerpf(hm2, clum * clum, alpha);
                var = clampf(m2 - m1 * m1, 0.0f, 16.0f);
            }
            c->accum_hdr[ci] = ocr; c->accum_hdr[ci + 1u] = ocg; c->accum_hdr[ci + 2u] = ocb; c->accum_hdr[ci + 3u] = ca;
            c->accum_moments[ci] = m1; c->accum_moments[ci + 1u] = m2;
            c->accum_moments[ci + 2u] = nlen; c->accum_moments[ci + 3u] = var;
            c->dst_cv[ci] = ocr; c->dst_cv[ci + 1u] = ocg; c->dst_cv[ci + 2u] = ocb; c->dst_cv[ci + 3u] = var;
        }
    }
}

static void bb_cpu_svgf_atrous_worker(uint32_t y0, uint32_t y1, void *vctx) {
    bb_cpu_svgf_ctx *c = (bb_cpu_svgf_ctx *)vctx;
    uint32_t w = c->w, h = c->h;
    int step = c->step;
    const float kw[5] = { 1.0f, 4.0f, 6.0f, 4.0f, 1.0f };
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t ci = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            if (c->aov_albedo[ci + 3u] < 0.5f) {
                memcpy(c->dst_cv + ci, c->src_cv + ci, 4u * sizeof(float));
                continue;
            }
            float cr = c->src_cv[ci], cg = c->src_cv[ci + 1u], cb = c->src_cv[ci + 2u];
            float var_p = fmaxf(c->src_cv[ci + 3u], 0.0f);
            float lum_p = bb_cpu_luma(cr, cg, cb);
            float ar = c->aov_albedo[ci], ag = c->aov_albedo[ci + 1u], ab = c->aov_albedo[ci + 2u];
            float nx_p = c->aov_normal[ci], ny_p = c->aov_normal[ci + 1u], nz_p = c->aov_normal[ci + 2u];
            float z_p = c->aov_normal[ci + 3u];
            float inv_sz = 1.0f / (0.08f * (float)step * fmaxf(z_p, 0.1f) + 1.0e-3f);
            float inv_sl = 1.0f / (4.0f * sqrtf(var_p) + 0.05f);

            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sv = 0.0f, wsum = 0.0f;
            for (int dy = -2; dy <= 2; ++dy) {
                int qy = (int)y + dy * step;
                if (qy < 0) qy = 0; else if (qy >= (int)h) qy = (int)h - 1;
                float wy = kw[dy + 2];
                for (int dx = -2; dx <= 2; ++dx) {
                    int qx = (int)x + dx * step;
                    if (qx < 0) qx = 0; else if (qx >= (int)w) qx = (int)w - 1;
                    size_t qi = ((size_t)qy * (size_t)w + (size_t)qx) * 4u;
                    if (c->aov_albedo[qi + 3u] < 0.5f) continue;
                    float ndot = nx_p * c->aov_normal[qi] + ny_p * c->aov_normal[qi + 1u] + nz_p * c->aov_normal[qi + 2u];
                    float wn = powf(fmaxf(0.0f, ndot), 16.0f);
                    float wz = expf(-fabsf(z_p - c->aov_normal[qi + 3u]) * inv_sz);
                    float qr = c->src_cv[qi], qg = c->src_cv[qi + 1u], qb = c->src_cv[qi + 2u];
                    float wl = expf(-fabsf(lum_p - bb_cpu_luma(qr, qg, qb)) * inv_sl);
                    float dar = ar - c->aov_albedo[qi];
                    float dag = ag - c->aov_albedo[qi + 1u];
                    float dab = ab - c->aov_albedo[qi + 2u];
                    float wa = expf(-(dar * dar + dag * dag + dab * dab) * 16.0f);
                    float wt = wy * kw[dx + 2] * wn * wz * wl * wa;
                    sr += qr * wt; sg += qg * wt; sb += qb * wt;
                    sv += (wt * wt) * fmaxf(c->src_cv[qi + 3u], 0.0f);
                    wsum += wt;
                }
            }
            if (wsum > 1.0e-6f) {
                float iw = 1.0f / wsum;
                c->dst_cv[ci] = sr * iw; c->dst_cv[ci + 1u] = sg * iw; c->dst_cv[ci + 2u] = sb * iw;
                c->dst_cv[ci + 3u] = clampf(sv * (iw * iw), 0.0f, 16.0f);
            } else {
                memcpy(c->dst_cv + ci, c->src_cv + ci, 4u * sizeof(float));
            }
        }
    }
}

static void bb_cpu_svgf_tonemap_worker(uint32_t y0, uint32_t y1, void *vctx) {
    bb_cpu_svgf_ctx *c = (bb_cpu_svgf_ctx *)vctx;
    uint32_t w = c->w;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t ci = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            bb_v3 mapped = bb_aces(v3(c->src_cv[ci], c->src_cv[ci + 1u], c->src_cv[ci + 2u]));
            float alpha = c->hdr[ci + 3u];
            c->out_rgba[ci] = bb_lin_to_srgb_u8(mapped.x);
            c->out_rgba[ci + 1u] = bb_lin_to_srgb_u8(mapped.y);
            c->out_rgba[ci + 2u] = bb_lin_to_srgb_u8(mapped.z);
            c->out_rgba[ci + 3u] = (uint8_t)clampf(alpha * 255.0f + 0.5f, 0.0f, 255.0f);
        }
    }
}

typedef struct {
    uint32_t w;
    uint32_t h;
    const float *hdr;
    uint8_t *out_rgba;
    int denoise;
} bb_tonemap_ctx;

static void bb_tonemap_row_worker(uint32_t y0, uint32_t y1, void *vctx) {
    bb_tonemap_ctx *c = (bb_tonemap_ctx *)vctx;
    uint32_t w = c->w, h = c->h;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t ci = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            bb_v3 col = v3(c->hdr[ci], c->hdr[ci + 1u], c->hdr[ci + 2u]);
            float alpha = c->hdr[ci + 3u];
            if (c->denoise) {
                bb_v3 sum = col;
                float wsum = 1.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = (int)y + dy;
                    if (ny < 0 || ny >= (int)h) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int nx = (int)x + dx;
                        if (nx < 0 || nx >= (int)w) continue;
                        size_t ni = ((size_t)ny * (size_t)w + (size_t)nx) * 4u;
                        bb_v3 nc = v3(c->hdr[ni], c->hdr[ni + 1u], c->hdr[ni + 2u]);
                        bb_v3 diff = v3_sub(nc, col);
                        float d2 = v3_dot(diff, diff);
                        float wt = expf(-d2 * 4.5f) * 0.65f;
                        sum = v3_add(sum, v3_scale(nc, wt));
                        wsum += wt;
                    }
                }
                col = v3_scale(sum, 1.0f / wsum);
            }
            bb_v3 mapped = bb_aces(col);
            c->out_rgba[ci] = bb_lin_to_srgb_u8(mapped.x);
            c->out_rgba[ci + 1u] = bb_lin_to_srgb_u8(mapped.y);
            c->out_rgba[ci + 2u] = bb_lin_to_srgb_u8(mapped.z);
            c->out_rgba[ci + 3u] = (uint8_t)clampf(alpha * 255.0f + 0.5f, 0.0f, 255.0f);
        }
    }
}

int32_t bb_cpu_trace_pt(const bb_pt_job *job, uint32_t requested_threads) {
    if (!job || !job->out_rgba || !job->params) return -1;
    if (job->width == 0u || job->height == 0u) return -1;

    size_t npx = (size_t)job->width * (size_t)job->height;
    float *hdr = (float *)calloc(npx * 4u, sizeof(float));
    if (!hdr) return -2;

    bb_v3 eye = v3(job->params[0], job->params[1], job->params[2]);
    float fov_deg = job->params[3] > 1.0f ? job->params[3] : 38.0f;
    bb_v3 target = v3(job->params[4], job->params[5], job->params[6]);
    bb_v3 up = v3(job->params[8], job->params[9], job->params[10]);
    if (v3_dot(up, up) < 1.0e-6f) up = v3(0.0f, 1.0f, 0.0f);

    bb_v3 fwd = v3_norm(v3_sub(target, eye));
    bb_v3 right = v3_norm(v3_cross(fwd, up));
    bb_v3 cup = v3_cross(right, fwd);
    float roll = job->params[29];
    if (fabsf(roll) > 1.0e-6f) {
        float cr = cosf(roll);
        float sr = sinf(roll);
        bb_v3 r0 = right;
        bb_v3 u0 = cup;
        right = v3_add(v3_scale(r0, cr), v3_scale(u0, sr));
        cup   = v3_sub(v3_scale(u0, cr), v3_scale(r0, sr));
    }
    float aperture = fmaxf(job->params[27], 0.0f);
    float focus_dist = job->params[28];
    if (focus_dist <= 0.0f) {
        bb_v3 delta = v3_sub(target, eye);
        focus_dist = sqrtf(v3_dot(delta, delta));
        if (focus_dist < 1.0e-4f) focus_dist = 1.0f;
    }

    int use_svgf = ((job->flags & BB_PT_FLAG_SVGF) != 0u) && !bb_cpu_env_disabled("BLENDER_BLOOD_SVGF");
    float *aov_albedo = NULL;
    float *aov_normal = NULL;
    float *aov_world_pos = NULL;
    if (use_svgf) {
        aov_albedo = (float *)calloc(npx * 4u, sizeof(float));
        aov_normal = (float *)calloc(npx * 4u, sizeof(float));
        aov_world_pos = (float *)calloc(npx * 4u, sizeof(float));
        if (!aov_albedo || !aov_normal || !aov_world_pos) {
            free(aov_albedo); free(aov_normal); free(aov_world_pos);
            aov_albedo = NULL; aov_normal = NULL; aov_world_pos = NULL;
            use_svgf = 0;
        }
    }

    bb_pt_ctx pctx;
    pctx.job = job;
    pctx.hdr = hdr;
    pctx.aov_albedo = aov_albedo;
    pctx.aov_normal = aov_normal;
    pctx.aov_world_pos = aov_world_pos;
    pctx.cam_eye = eye;
    pctx.cam_fwd = fwd;
    pctx.cam_right = right;
    pctx.cam_up = cup;
    pctx.tan_half_fov = tanf(fov_deg * BB_PI / 360.0f);
    pctx.aspect = (float)job->width / (float)job->height;
    pctx.aperture = aperture;
    pctx.focus_dist = focus_dist;

    bb_mt_run_tiles_c(job->width, job->height, 16u, requested_threads, bb_pt_tile_worker, &pctx);

    if (use_svgf) {
        bb_cpu_svgf_lock();
        if (bb_cpu_svgf_ensure_locked(npx) == 0) {
            bb_cpu_svgf_cam cur_cam;
            bb_cpu_svgf_build_cam(eye, fwd, right, cup, fov_deg, pctx.aspect, pctx.tan_half_fov, &cur_cam);
            int reset = (!g_cpu_svgf.valid ||
                         (job->flags & BB_PT_FLAG_SVGF_RESET) != 0u ||
                         g_cpu_svgf.w != job->width ||
                         g_cpu_svgf.h != job->height ||
                         bb_cpu_svgf_is_teleport(&g_cpu_svgf.prev_cam, &cur_cam)) ? 1 : 0;

            bb_cpu_svgf_ctx sctx;
            memset(&sctx, 0, sizeof(sctx));
            sctx.w = job->width;
            sctx.h = job->height;
            sctx.reset = reset;
            sctx.hdr = hdr;
            sctx.aov_albedo = aov_albedo;
            sctx.aov_normal = aov_normal;
            sctx.aov_world_pos = aov_world_pos;
            sctx.prev_hdr = g_cpu_svgf.prev_hdr;
            sctx.prev_moments = g_cpu_svgf.prev_moments;
            sctx.prev_albedo = g_cpu_svgf.prev_albedo;
            sctx.prev_normal = g_cpu_svgf.prev_normal;
            sctx.accum_hdr = g_cpu_svgf.accum_hdr;
            sctx.accum_moments = g_cpu_svgf.accum_moments;
            sctx.dst_cv = g_cpu_svgf.ping;
            sctx.out_rgba = job->out_rgba;
            sctx.prev_cam = g_cpu_svgf.prev_cam;

            bb_mt_run_rows_c(job->height, 16u, requested_threads, bb_cpu_svgf_temporal_worker, &sctx);

            const int steps[3] = { 1, 2, 4 };
            float *src_cv = g_cpu_svgf.ping;
            float *dst_cv = g_cpu_svgf.pong;
            for (int it = 0; it < 3; ++it) {
                sctx.step = steps[it];
                sctx.src_cv = src_cv;
                sctx.dst_cv = dst_cv;
                bb_mt_run_rows_c(job->height, 16u, requested_threads, bb_cpu_svgf_atrous_worker, &sctx);
                float *tmp = src_cv; src_cv = dst_cv; dst_cv = tmp;
            }
            sctx.src_cv = src_cv;
            bb_mt_run_rows_c(job->height, 16u, requested_threads, bb_cpu_svgf_tonemap_worker, &sctx);

            size_t copy_bytes = npx * 4u * sizeof(float);
            memcpy(g_cpu_svgf.prev_hdr, g_cpu_svgf.accum_hdr, copy_bytes);
            memcpy(g_cpu_svgf.prev_moments, g_cpu_svgf.accum_moments, copy_bytes);
            memcpy(g_cpu_svgf.prev_albedo, aov_albedo, copy_bytes);
            memcpy(g_cpu_svgf.prev_normal, aov_normal, copy_bytes);
            g_cpu_svgf.prev_cam = cur_cam;
            g_cpu_svgf.w = job->width;
            g_cpu_svgf.h = job->height;
            g_cpu_svgf.valid = 1;
        } else {
            use_svgf = 0;
        }
        bb_cpu_svgf_unlock();
    }

    if (!use_svgf) {
        bb_tonemap_ctx tctx;
        tctx.w = job->width;
        tctx.h = job->height;
        tctx.hdr = hdr;
        tctx.out_rgba = job->out_rgba;
        tctx.denoise = (job->flags & BB_PT_FLAG_DENOISE) != 0u;
        bb_mt_run_rows_c(job->height, 16u, requested_threads, bb_tonemap_row_worker, &tctx);
    }

    free(aov_albedo);
    free(aov_normal);
    free(aov_world_pos);
    free(hdr);
    return 0;
}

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
) {
    if (!params || params_len < BB_PT_PARAM_MIN_FLOATS || !out_rgba) return -1;
    float params_buf[BB_PT_PARAM_FLOATS];
    memset(params_buf, 0, sizeof(params_buf));
    size_t copy_p = params_len < BB_PT_PARAM_FLOATS ? params_len : BB_PT_PARAM_FLOATS;
    memcpy(params_buf, params, copy_p * sizeof(float));

    uint32_t w = (uint32_t)params_buf[16];
    uint32_t h = (uint32_t)params_buf[17];
    if (w == 0u || h == 0u) return -1;
    size_t need_bytes = (size_t)w * (size_t)h * 4u;
    if (out_len < need_bytes) return -1;

    bb_pt_job job;
    memset(&job, 0, sizeof(job));
    job.nodes = nodes;
    job.node_count = nodes_len / BB_PT_NODE_FLOATS;
    job.tris = tris;
    job.tri_mats = (tri_mats_len > 0) ? tri_mats : NULL;
    job.tri_count = tris_len / BB_PT_TRI_FLOATS;
    job.mats = (mats_len >= BB_PT_MAT_FLOATS) ? mats : NULL;
    job.mat_count = mats_len / BB_PT_MAT_FLOATS;
    job.lights = (lights_len >= BB_PT_LIGHT_FLOATS) ? lights : NULL;
    job.light_count = lights_len / BB_PT_LIGHT_FLOATS;
    job.env_w = (uint32_t)params_buf[22];
    job.env_h = (uint32_t)params_buf[23];
    if (job.env_w > 0u && job.env_h > 0u && env_len >= (size_t)job.env_w * (size_t)job.env_h * 3u) {
        job.env_rgb = env_rgb;
    }
    job.params = params_buf;
    job.width = w;
    job.height = h;
    job.samples = (uint32_t)params_buf[18];
    job.bounces = (uint32_t)params_buf[19];
    job.seed = (uint32_t)params_buf[20];
    job.flags = bb_u32_from_f32(params_buf[21]);
    job.out_rgba = out_rgba;

    uint32_t tex_count = (tex_data && tex_data_len > 0u && tex_meta && tex_meta_len >= BB_PT_TEX_META_INTS)
        ? (uint32_t)(tex_meta_len / BB_PT_TEX_META_INTS)
        : 0u;
    if (tex_count > 0u) {
        job.tex_data = tex_data;
        job.tex_data_bytes = tex_data_len;
        job.tex_meta = tex_meta;
        job.tex_count = tex_count;
    }

    // Try optional GPU compute backend (Metal / CUDA / Vulkan) first when requested/auto.
    if (backend_req != BB_BACKEND_CPU) {
        if (bb_gpu_dispatch_pt_tex(&job, job.tex_data, job.tex_data_bytes, job.tex_meta, job.tex_count, backend_req) == 0) {
            return bb_gpu_active_backend_id(backend_req);
        }
    }

    // Automatic multi-threaded CPU fallback (pthreads / Win32 threads).
    int32_t rc = bb_cpu_trace_pt(&job, requested_threads);
    return (rc == 0) ? BB_BACKEND_CPU : rc;
}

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
) {
    return bb_backend_trace_pt_tex(
        nodes, nodes_len,
        tris, tris_len,
        tri_mats, tri_mats_len,
        mats, mats_len,
        lights, lights_len,
        env_rgb, env_len,
        NULL, 0u,
        NULL, 0u,
        params, params_len,
        backend_req, requested_threads,
        out_rgba, out_len
    );
}

// ---------------------------------------------------------------------------
// Fast C 8-bin SAH BVH builder (bb_build_bvh_flat)
// ---------------------------------------------------------------------------

#define BB_SAH_BINS 8u
#define BB_BVH_MAX_DEPTH 32u
#define BB_BVH_LEAF_MAX 4u

typedef struct {
    float minx, miny, minz;
    float maxx, maxy, maxz;
    float cx, cy, cz;
} bb_tri_bounds;

typedef struct {
    float minx, miny, minz;
    float maxx, maxy, maxz;
    uint32_t count;
} bb_sah_bin;

static inline void bb_aabb_reset(float *mnx, float *mny, float *mnz, float *mxx, float *mxy, float *mxz) {
    *mnx = FLT_MAX; *mny = FLT_MAX; *mnz = FLT_MAX;
    *mxx = -FLT_MAX; *mxy = -FLT_MAX; *mxz = -FLT_MAX;
}

static inline void bb_aabb_grow_box(
    float *mnx, float *mny, float *mnz, float *mxx, float *mxy, float *mxz,
    float bmnx, float bmny, float bmnz, float bmxx, float bmxy, float bmxz
) {
    if (bmnx < *mnx) *mnx = bmnx;
    if (bmny < *mny) *mny = bmny;
    if (bmnz < *mnz) *mnz = bmnz;
    if (bmxx > *mxx) *mxx = bmxx;
    if (bmxy > *mxy) *mxy = bmxy;
    if (bmxz > *mxz) *mxz = bmxz;
}

static inline float bb_aabb_area(float mnx, float mny, float mnz, float mxx, float mxy, float mxz) {
    float dx = mxx - mnx;
    float dy = mxy - mny;
    float dz = mxz - mnz;
    if (dx < 0.0f) dx = 0.0f;
    if (dy < 0.0f) dy = 0.0f;
    if (dz < 0.0f) dz = 0.0f;
    return 2.0f * (dx * dy + dy * dz + dz * dx);
}

typedef struct {
    const bb_tri_bounds *tb;
    uint32_t *order;
    float *nodes;
    uint32_t node_count;
    uint32_t max_nodes;
    int overflow;
} bb_sah_ctx;

static int32_t bb_sah_build_rec(bb_sah_ctx *ctx, uint32_t start, uint32_t count, uint32_t depth) {
    if (ctx->node_count >= ctx->max_nodes) {
        ctx->overflow = 1;
        return -1;
    }
    uint32_t ni = ctx->node_count++;

    float mnx, mny, mnz, mxx, mxy, mxz;
    float cmnx, cmny, cmnz, cmxx, cmxy, cmxz;
    bb_aabb_reset(&mnx, &mny, &mnz, &mxx, &mxy, &mxz);
    bb_aabb_reset(&cmnx, &cmny, &cmnz, &cmxx, &cmxy, &cmxz);

    const bb_tri_bounds *tb = ctx->tb;
    uint32_t *ord = ctx->order;
    for (uint32_t i = start; i < start + count; ++i) {
        const bb_tri_bounds *b = &tb[ord[i]];
        bb_aabb_grow_box(&mnx, &mny, &mnz, &mxx, &mxy, &mxz, b->minx, b->miny, b->minz, b->maxx, b->maxy, b->maxz);
        if (b->cx < cmnx) cmnx = b->cx;
        if (b->cy < cmny) cmny = b->cy;
        if (b->cz < cmnz) cmnz = b->cz;
        if (b->cx > cmxx) cmxx = b->cx;
        if (b->cy > cmxy) cmxy = b->cy;
        if (b->cz > cmxz) cmxz = b->cz;
    }

    float *nd = ctx->nodes + (size_t)ni * BB_PT_NODE_FLOATS;
    if (count <= BB_BVH_LEAF_MAX || depth >= BB_BVH_MAX_DEPTH) {
        nd[0] = mnx; nd[1] = mny; nd[2] = mnz;
        nd[3] = bb_f32_from_i32((int32_t)start);
        nd[4] = mxx; nd[5] = mxy; nd[6] = mxz;
        nd[7] = bb_f32_from_i32((int32_t)count);
        return (int32_t)ni;
    }

    float parent_area = bb_aabb_area(mnx, mny, mnz, mxx, mxy, mxz);
    float leaf_cost = (float)count * 1.5f;
    float best_cost = FLT_MAX;
    int best_axis = -1;
    uint32_t best_split_bin = 0u;
    float best_cmin = 0.0f;
    float best_scale = 0.0f;

    float cmins[3] = { cmnx, cmny, cmnz };
    float cext[3] = { cmxx - cmnx, cmxy - cmny, cmxz - cmnz };
    int start_axis = 0;
    int end_axis = 3;
    // For nodes > 64 tris, split on the longest centroid axis (nearly identical SAH quality, ~2x faster build).
    if (count > 64u) {
        int longest = (cext[0] >= cext[1] && cext[0] >= cext[2]) ? 0 : (cext[1] >= cext[2] ? 1 : 2);
        start_axis = longest;
        end_axis = longest + 1;
    }

    for (int axis = start_axis; axis < end_axis; ++axis) {
        float ext = cext[axis];
        if (ext <= 1.0e-7f) continue;

        bb_sah_bin bins[BB_SAH_BINS];
        for (uint32_t k = 0u; k < BB_SAH_BINS; ++k) {
            bb_aabb_reset(&bins[k].minx, &bins[k].miny, &bins[k].minz, &bins[k].maxx, &bins[k].maxy, &bins[k].maxz);
            bins[k].count = 0u;
        }
        float scale = (float)BB_SAH_BINS / ext;
        float cmin = cmins[axis];
        for (uint32_t i = start; i < start + count; ++i) {
            const bb_tri_bounds *b = &tb[ord[i]];
            float c = (axis == 0) ? b->cx : (axis == 1 ? b->cy : b->cz);
            int bi = (int)((c - cmin) * scale);
            if (bi < 0) bi = 0;
            if (bi >= (int)BB_SAH_BINS) bi = (int)BB_SAH_BINS - 1;
            bb_sah_bin *bn = &bins[bi];
            if (b->minx < bn->minx) bn->minx = b->minx;
            if (b->miny < bn->miny) bn->miny = b->miny;
            if (b->minz < bn->minz) bn->minz = b->minz;
            if (b->maxx > bn->maxx) bn->maxx = b->maxx;
            if (b->maxy > bn->maxy) bn->maxy = b->maxy;
            if (b->maxz > bn->maxz) bn->maxz = b->maxz;
            bn->count++;
        }

        // Sweep left-to-right and right-to-left across the 7 split planes.
        float l_area[BB_SAH_BINS - 1u];
        uint32_t l_cnt[BB_SAH_BINS - 1u];
        float r_area[BB_SAH_BINS - 1u];
        uint32_t r_cnt[BB_SAH_BINS - 1u];

        float lx0, ly0, lz0, lx1, ly1, lz1;
        bb_aabb_reset(&lx0, &ly0, &lz0, &lx1, &ly1, &lz1);
        uint32_t lc = 0u;
        for (uint32_t k = 0u; k < BB_SAH_BINS - 1u; ++k) {
            if (bins[k].count > 0u) {
                bb_aabb_grow_box(&lx0, &ly0, &lz0, &lx1, &ly1, &lz1,
                                 bins[k].minx, bins[k].miny, bins[k].minz,
                                 bins[k].maxx, bins[k].maxy, bins[k].maxz);
                lc += bins[k].count;
            }
            l_cnt[k] = lc;
            l_area[k] = (lc > 0u) ? bb_aabb_area(lx0, ly0, lz0, lx1, ly1, lz1) : 0.0f;
        }

        float rx0, ry0, rz0, rx1, ry1, rz1;
        bb_aabb_reset(&rx0, &ry0, &rz0, &rx1, &ry1, &rz1);
        uint32_t rc = 0u;
        for (int k = (int)BB_SAH_BINS - 1; k >= 1; --k) {
            if (bins[k].count > 0u) {
                bb_aabb_grow_box(&rx0, &ry0, &rz0, &rx1, &ry1, &rz1,
                                 bins[k].minx, bins[k].miny, bins[k].minz,
                                 bins[k].maxx, bins[k].maxy, bins[k].maxz);
                rc += bins[k].count;
            }
            r_cnt[k - 1] = rc;
            r_area[k - 1] = (rc > 0u) ? bb_aabb_area(rx0, ry0, rz0, rx1, ry1, rz1) : 0.0f;
        }

        float inv_pa = (parent_area > 1.0e-12f) ? (1.0f / parent_area) : 0.0f;
        for (uint32_t k = 0u; k < BB_SAH_BINS - 1u; ++k) {
            if (l_cnt[k] == 0u || r_cnt[k] == 0u) continue;
            float cost = 1.0f + 1.5f * inv_pa * (
                (float)l_cnt[k] * l_area[k] + (float)r_cnt[k] * r_area[k]
            );
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_split_bin = k + 1u;
                best_cmin = cmin;
                best_scale = scale;
            }
        }
    }

    // For small nodes where SAH says splitting does not beat intersecting directly, emit leaf.
    if (count <= 8u && best_axis >= 0 && best_cost >= leaf_cost) {
        nd[0] = mnx; nd[1] = mny; nd[2] = mnz;
        nd[3] = bb_f32_from_i32((int32_t)start);
        nd[4] = mxx; nd[5] = mxy; nd[6] = mxz;
        nd[7] = bb_f32_from_i32((int32_t)count);
        return (int32_t)ni;
    }

    uint32_t left_count = 0u;
    if (best_axis >= 0) {
        uint32_t lo = start;
        uint32_t hi = start + count;
        while (lo < hi) {
            const bb_tri_bounds *b = &tb[ord[lo]];
            float c = (best_axis == 0) ? b->cx : (best_axis == 1 ? b->cy : b->cz);
            int bi = (int)((c - best_cmin) * best_scale);
            if (bi < 0) bi = 0;
            if (bi >= (int)BB_SAH_BINS) bi = (int)BB_SAH_BINS - 1;
            if ((uint32_t)bi < best_split_bin) {
                lo++;
            } else {
                hi--;
                uint32_t tmp = ord[lo];
                ord[lo] = ord[hi];
                ord[hi] = tmp;
            }
        }
        left_count = lo - start;
    }

    if (left_count == 0u || left_count == count) {
        left_count = count / 2u;
    }

    int32_t left = bb_sah_build_rec(ctx, start, left_count, depth + 1u);
    if (left < 0) return -1;
    int32_t right = bb_sah_build_rec(ctx, start + left_count, count - left_count, depth + 1u);
    if (right < 0) return -1;

    // Recompute pointer in case caller inspects (nodes is fixed capacity, safe either way).
    nd = ctx->nodes + (size_t)ni * BB_PT_NODE_FLOATS;
    nd[0] = mnx; nd[1] = mny; nd[2] = mnz;
    nd[3] = bb_f32_from_i32(left);
    nd[4] = mxx; nd[5] = mxy; nd[6] = mxz;
    nd[7] = bb_f32_from_i32(-right);
    return (int32_t)ni;
}

int32_t bb_build_bvh_flat(
    const float *tris_f32,
    uint32_t tri_count,
    float *out_nodes_f32,
    uint32_t max_nodes,
    uint32_t *out_node_count,
    uint32_t *out_tri_order
) {
    if (!out_node_count) return -1;
    *out_node_count = 0u;
    if (tri_count == 0u) return 0;
    if (!tris_f32 || !out_nodes_f32 || max_nodes == 0u || !out_tri_order) return -1;

    bb_tri_bounds *tb = (bb_tri_bounds *)malloc((size_t)tri_count * sizeof(bb_tri_bounds));
    if (!tb) return -2;

    for (uint32_t i = 0u; i < tri_count; ++i) {
        const float *t = tris_f32 + (size_t)i * BB_PT_TRI_FLOATS;
        float p0x = t[0], p0y = t[1], p0z = t[2];
        float p1x = p0x + t[3], p1y = p0y + t[4], p1z = p0z + t[5];
        float p2x = p0x + t[6], p2y = p0y + t[7], p2z = p0z + t[8];
        tb[i].minx = fminf(p0x, fminf(p1x, p2x));
        tb[i].miny = fminf(p0y, fminf(p1y, p2y));
        tb[i].minz = fminf(p0z, fminf(p1z, p2z));
        tb[i].maxx = fmaxf(p0x, fmaxf(p1x, p2x));
        tb[i].maxy = fmaxf(p0y, fmaxf(p1y, p2y));
        tb[i].maxz = fmaxf(p0z, fmaxf(p1z, p2z));
        tb[i].cx = (p0x + p1x + p2x) * (1.0f / 3.0f);
        tb[i].cy = (p0y + p1y + p2y) * (1.0f / 3.0f);
        tb[i].cz = (p0z + p1z + p2z) * (1.0f / 3.0f);
        out_tri_order[i] = i;
    }

    bb_sah_ctx ctx;
    ctx.tb = tb;
    ctx.order = out_tri_order;
    ctx.nodes = out_nodes_f32;
    ctx.node_count = 0u;
    ctx.max_nodes = max_nodes;
    ctx.overflow = 0;

    int32_t root = bb_sah_build_rec(&ctx, 0u, tri_count, 0u);
    free(tb);

    if (root < 0) {
        return ctx.overflow ? -3 : -1;
    }
    *out_node_count = ctx.node_count;
    return 0;
}

int32_t bb_build_bvh_flat_slice(
    const float *tris_f32, size_t tris_len,
    uint32_t tri_count,
    float *out_nodes_f32, size_t out_nodes_len,
    uint32_t max_nodes,
    uint32_t *out_node_count, size_t out_node_count_len,
    uint32_t *out_tri_order, size_t out_tri_order_len
) {
    if (!out_node_count || out_node_count_len < 1u) return -1;
    if (tri_count == 0u) {
        out_node_count[0] = 0u;
        return 0;
    }
    if (tris_len < (size_t)tri_count * BB_PT_TRI_FLOATS) return -1;
    if (out_nodes_len < (size_t)max_nodes * BB_PT_NODE_FLOATS) return -1;
    if (out_tri_order_len < (size_t)tri_count) return -1;
    return bb_build_bvh_flat(tris_f32, tri_count, out_nodes_f32, max_nodes, out_node_count, out_tri_order);
}

// ---------------------------------------------------------------------------
// High-level raw indexed mesh path trace (uses 8-bin SAH bb_build_bvh_flat)
// ---------------------------------------------------------------------------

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
) {
    if (!positions || !indices || !params || !out_rgba || params_len < BB_PT_PARAM_MIN_FLOATS) return -1;
    size_t vcount = pos_len / 3u;
    size_t tcount = idx_len / 3u;
    if (vcount == 0u || tcount == 0u) return -1;
    int has_nrm = (normals != NULL && nrm_len >= vcount * 3u);

    float *raw_tris = (float *)calloc(tcount * BB_PT_TRI_FLOATS, sizeof(float));
    int32_t *raw_mats = (int32_t *)calloc(tcount, sizeof(int32_t));
    if (!raw_tris || !raw_mats) {
        free(raw_tris);
        free(raw_mats);
        return -2;
    }

    size_t valid_tris = 0u;
    for (size_t t = 0u; t < tcount; ++t) {
        uint32_t i0 = indices[t * 3u];
        uint32_t i1 = indices[t * 3u + 1u];
        uint32_t i2 = indices[t * 3u + 2u];
        if (i0 >= vcount || i1 >= vcount || i2 >= vcount) continue;
        bb_v3 p0 = v3(positions[i0 * 3u], positions[i0 * 3u + 1u], positions[i0 * 3u + 2u]);
        bb_v3 p1 = v3(positions[i1 * 3u], positions[i1 * 3u + 1u], positions[i1 * 3u + 2u]);
        bb_v3 p2 = v3(positions[i2 * 3u], positions[i2 * 3u + 1u], positions[i2 * 3u + 2u]);
        bb_v3 e1 = v3_sub(p1, p0);
        bb_v3 e2 = v3_sub(p2, p0);
        bb_v3 fn = v3_cross(e1, e2);
        bb_v3 n0 = has_nrm ? v3(normals[i0 * 3u], normals[i0 * 3u + 1u], normals[i0 * 3u + 2u]) : fn;
        bb_v3 n1 = has_nrm ? v3(normals[i1 * 3u], normals[i1 * 3u + 1u], normals[i1 * 3u + 2u]) : fn;
        bb_v3 n2 = has_nrm ? v3(normals[i2 * 3u], normals[i2 * 3u + 1u], normals[i2 * 3u + 2u]) : fn;

        float *dt = raw_tris + valid_tris * BB_PT_TRI_FLOATS;
        dt[0] = p0.x; dt[1] = p0.y; dt[2] = p0.z;
        dt[3] = e1.x; dt[4] = e1.y; dt[5] = e1.z;
        dt[6] = e2.x; dt[7] = e2.y; dt[8] = e2.z;
        dt[9] = n0.x; dt[10] = n0.y; dt[11] = n0.z;
        dt[12] = n1.x; dt[13] = n1.y; dt[14] = n1.z;
        dt[15] = n2.x; dt[16] = n2.y; dt[17] = n2.z;
        raw_mats[valid_tris] = (tri_mats && t < tri_mats_len) ? tri_mats[t] : 0;
        valid_tris++;
    }

    int32_t rc = -1;
    if (valid_tris > 0u) {
        uint32_t max_nodes = (uint32_t)(valid_tris * 2u + 16u);
        uint32_t node_count = 0u;
        float *nodes = (float *)malloc((size_t)max_nodes * BB_PT_NODE_FLOATS * sizeof(float));
        uint32_t *order = (uint32_t *)malloc(valid_tris * sizeof(uint32_t));
        float *ord_tris = (float *)malloc(valid_tris * BB_PT_TRI_FLOATS * sizeof(float));
        int32_t *ord_mats = (int32_t *)malloc(valid_tris * sizeof(int32_t));
        if (nodes && order && ord_tris && ord_mats) {
            if (bb_build_bvh_flat(raw_tris, (uint32_t)valid_tris, nodes, max_nodes, &node_count, order) == 0) {
                for (size_t i = 0u; i < valid_tris; ++i) {
                    uint32_t src = order[i];
                    memcpy(ord_tris + i * BB_PT_TRI_FLOATS, raw_tris + (size_t)src * BB_PT_TRI_FLOATS, BB_PT_TRI_FLOATS * sizeof(float));
                    ord_mats[i] = raw_mats[src];
                }
                rc = bb_backend_trace_pt(
                    nodes, (size_t)node_count * BB_PT_NODE_FLOATS,
                    ord_tris, valid_tris * BB_PT_TRI_FLOATS,
                    ord_mats, valid_tris,
                    mats, mats_len,
                    NULL, 0u,
                    NULL, 0u,
                    params, params_len,
                    backend_req, requested_threads,
                    out_rgba, out_len
                );
            }
        }
        free(nodes);
        free(order);
        free(ord_tris);
        free(ord_mats);
    }

    free(raw_tris);
    free(raw_mats);
    return rc;
}
