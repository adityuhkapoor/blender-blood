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
} bb_hit;

static inline int bb_ray_aabb(bb_v3 ro, bb_v3 inv_d, bb_v3 bmin, bb_v3 bmax, float tmax) {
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

    return thit >= fmaxf(tmin, 0.0f) && tmin <= tmax;
}

static inline int bb_ray_tri(bb_v3 ro, bb_v3 rd, const float *tri, float tmax, float *out_t, float *out_u, float *out_v) {
    bb_v3 p0 = v3(tri[0], tri[1], tri[2]);
    bb_v3 e1 = v3(tri[3], tri[4], tri[5]);
    bb_v3 e2 = v3(tri[6], tri[7], tri[8]);
    bb_v3 h = v3_cross(rd, e2);
    float a = v3_dot(e1, h);
    if (fabsf(a) < 1.0e-7f) return 0;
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
                int32_t right = -rc;
                if (sp + 2 < 64) {
                    stack[sp++] = right;
                    stack[sp++] = lf;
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
            if (sp + 2 < 64) {
                stack[sp++] = -rc;
                stack[sp++] = lf;
            }
        }
    }
    return 0;
}

static bb_v3 bb_trace_ray(const bb_pt_job *job, bb_v3 ro, bb_v3 rd, uint32_t *rng, float *out_alpha) {
    bb_v3 radiance = v3(0.0f, 0.0f, 0.0f);
    bb_v3 throughput = v3(1.0f, 1.0f, 1.0f);
    float exposure = job->params[7];
    if (exposure <= 0.0f) exposure = 1.0f;
    uint32_t max_bounces = job->bounces == 0u ? 1u : job->bounces;
    if (max_bounces > 8u) max_bounces = 8u;
    int transparent = (job->flags & BB_PT_FLAG_TRANSPARENT) != 0u;
    *out_alpha = 1.0f;

    for (uint32_t bounce = 0; bounce < max_bounces; ++bounce) {
        bb_hit hit;
        if (!bb_trace_closest(job, ro, rd, 1.0e20f, &hit)) {
            if (bounce == 0 && transparent) {
                *out_alpha = 0.0f;
                return v3(0.0f, 0.0f, 0.0f);
            }
            radiance = v3_add(radiance, v3_mul(throughput, bb_eval_env(job, rd)));
            break;
        }

        bb_v3 base = v3(0.76f, 0.78f, 0.82f);
        float metallic = 0.08f;
        float roughness = 0.42f;
        bb_v3 emissive = v3(0.0f, 0.0f, 0.0f);

        if (hit.is_floor) {
            base = v3(0.11f, 0.12f, 0.15f);
            metallic = 0.0f;
            roughness = clampf(job->params[14], 0.04f, 1.0f);
            float refl = clampf(job->params[15], 0.0f, 1.0f);
            if (refl > 0.01f) metallic = refl * 0.65f;
        } else {
            int32_t mi = job->tri_mats ? job->tri_mats[hit.tri_idx] : 0;
            if (mi >= 0 && (size_t)mi < job->mat_count && job->mats) {
                const float *m = job->mats + (size_t)mi * BB_PT_MAT_FLOATS;
                base = v3(m[0], m[1], m[2]);
                metallic = clampf(m[4], 0.0f, 1.0f);
                roughness = clampf(m[5], 0.04f, 1.0f);
                emissive = v3(m[8], m[9], m[10]);
            }
        }

        radiance = v3_add(radiance, v3_mul(throughput, emissive));

        bb_v3 n = hit.nrm;
        bb_v3 v = v3_scale(rd, -1.0f);
        float ndotv = clampf(v3_dot(n, v), 0.001f, 1.0f);
        bb_v3 f0 = v3(lerpf(0.04f, base.x, metallic), lerpf(0.04f, base.y, metallic), lerpf(0.04f, base.z, metallic));

        // Direct lighting (NEE) from area lights
        for (size_t li = 0; li < job->light_count && job->lights; ++li) {
            const float *l = job->lights + li * BB_PT_LIGHT_FLOATS;
            bb_v3 lpos = v3(l[0], l[1], l[2]);
            float hw = l[3];
            bb_v3 ldir = v3(l[4], l[5], l[6]);
            float hh = l[7];
            bb_v3 lu = v3(l[8], l[9], l[10]);
            float intensity = l[11];
            bb_v3 lv = v3(l[12], l[13], l[14]);
            bb_v3 lcol = v3(l[15], l[16], l[17]);

            float su = (bb_rng_f32(rng) * 2.0f - 1.0f) * hw;
            float sv = (bb_rng_f32(rng) * 2.0f - 1.0f) * hh;
            bb_v3 sp = v3_add(lpos, v3_add(v3_scale(lu, su), v3_scale(lv, sv)));
            bb_v3 to_l = v3_sub(sp, hit.pos);
            float dist2 = v3_dot(to_l, to_l);
            if (dist2 < 1.0e-5f) continue;
            float dist = sqrtf(dist2);
            bb_v3 wi = v3_scale(to_l, 1.0f / dist);
            float ndotl = v3_dot(n, wi);
            if (ndotl <= 0.0f) continue;
            float lcos = fmaxf(0.0f, -v3_dot(ldir, wi));
            if (lcos <= 0.0f) continue;

            bb_v3 shadow_o = v3_add(hit.pos, v3_scale(n, 0.002f));
            if (!bb_trace_occluded(job, shadow_o, wi, dist - 0.004f)) {
                float area = fmaxf(4.0f * hw * hh, 0.01f);
                float geom = (ndotl * lcos * area) / dist2;
                float a = roughness * roughness;
                float a2 = a * a;
                bb_v3 h = v3_norm(v3_add(v, wi));
                float ndoth = clampf(v3_dot(n, h), 0.0f, 1.0f);
                float vdoth = clampf(v3_dot(v, h), 0.0f, 1.0f);
                float dd = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
                float D = a2 / (BB_PI * dd * dd + 1.0e-7f);
                float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
                float G = (ndotv / (ndotv * (1.0f - k) + k)) * (ndotl / (ndotl * (1.0f - k) + k + 1.0e-7f));
                float fr = powf(1.0f - vdoth, 5.0f);
                bb_v3 F = v3(f0.x + (1.0f - f0.x) * fr, f0.y + (1.0f - f0.y) * fr, f0.z + (1.0f - f0.z) * fr);
                bb_v3 spec = v3_scale(F, (D * G) / (4.0f * ndotv * ndotl + 1.0e-5f));
                bb_v3 diff = v3_scale(base, (1.0f - metallic) / BB_PI);
                bb_v3 contrib = v3_mul(v3_scale(lcol, intensity * geom), v3_add(diff, spec));
                radiance = v3_add(radiance, v3_mul(throughput, contrib));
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
                if (!bb_trace_occluded(job, shadow_o, kdir, 1.0e20f)) {
                    bb_v3 diff = v3_scale(base, (1.0f - metallic) / BB_PI);
                    float a = roughness * roughness;
                    float a2 = a * a;
                    bb_v3 h = v3_norm(v3_add(v, kdir));
                    float ndoth = clampf(v3_dot(n, h), 0.0f, 1.0f);
                    float dd = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
                    float D = a2 / (BB_PI * dd * dd + 1.0e-7f);
                    float spec_s = D * 0.25f;
                    bb_v3 spec = v3_scale(f0, spec_s);
                    bb_v3 kcol = v3(2.8f, 2.66f, 2.48f);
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
    }

    return v3_scale(radiance, exposure);
}

typedef struct {
    const bb_pt_job *job;
    float *hdr; // w * h * 4 (r,g,b,a)
    bb_v3 cam_eye;
    bb_v3 cam_fwd;
    bb_v3 cam_right;
    bb_v3 cam_up;
    float tan_half_fov;
    float aspect;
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

    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            uint32_t rng = bb_hash_u32(x * 1973u ^ y * 9277u ^ job->seed * 26699u ^ 0x9e3779b9u);
            bb_v3 acc = v3(0.0f, 0.0f, 0.0f);
            float alpha_acc = 0.0f;
            for (uint32_t s = 0; s < spp; ++s) {
                float jx = bb_rng_f32(&rng);
                float jy = bb_rng_f32(&rng);
                float ndc_x = (((float)x + jx) / (float)w) * 2.0f - 1.0f;
                float ndc_y = 1.0f - (((float)y + jy) / (float)h) * 2.0f;
                bb_v3 rd = v3_norm(v3_add(
                    c->cam_fwd,
                    v3_add(
                        v3_scale(c->cam_right, ndc_x * c->aspect * c->tan_half_fov),
                        v3_scale(c->cam_up, ndc_y * c->tan_half_fov)
                    )
                ));
                float a = 1.0f;
                bb_v3 col = bb_trace_ray(job, c->cam_eye, rd, &rng, &a);
                // Firefly clamp
                col.x = fminf(col.x, 16.0f);
                col.y = fminf(col.y, 16.0f);
                col.z = fminf(col.z, 16.0f);
                acc = v3_add(acc, col);
                alpha_acc += a;
            }
            size_t pi = ((size_t)y * (size_t)w + (size_t)x) * 4u;
            c->hdr[pi] = acc.x * inv_spp;
            c->hdr[pi + 1u] = acc.y * inv_spp;
            c->hdr[pi + 2u] = acc.z * inv_spp;
            c->hdr[pi + 3u] = clampf(alpha_acc * inv_spp, 0.0f, 1.0f);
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

    bb_pt_ctx pctx;
    pctx.job = job;
    pctx.hdr = hdr;
    pctx.cam_eye = eye;
    pctx.cam_fwd = fwd;
    pctx.cam_right = right;
    pctx.cam_up = cup;
    pctx.tan_half_fov = tanf(fov_deg * BB_PI / 360.0f);
    pctx.aspect = (float)job->width / (float)job->height;

    bb_mt_run_tiles_c(job->width, job->height, 16u, requested_threads, bb_pt_tile_worker, &pctx);

    bb_tonemap_ctx tctx;
    tctx.w = job->width;
    tctx.h = job->height;
    tctx.hdr = hdr;
    tctx.out_rgba = job->out_rgba;
    tctx.denoise = (job->flags & BB_PT_FLAG_DENOISE) != 0u;
    bb_mt_run_rows_c(job->height, 16u, requested_threads, bb_tonemap_row_worker, &tctx);

    free(hdr);
    return 0;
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
    if (!params || params_len < BB_PT_PARAM_FLOATS || !out_rgba) return -1;
    uint32_t w = (uint32_t)params[16];
    uint32_t h = (uint32_t)params[17];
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
    job.env_w = (uint32_t)params[22];
    job.env_h = (uint32_t)params[23];
    if (job.env_w > 0u && job.env_h > 0u && env_len >= (size_t)job.env_w * (size_t)job.env_h * 3u) {
        job.env_rgb = env_rgb;
    }
    job.params = params;
    job.width = w;
    job.height = h;
    job.samples = (uint32_t)params[18];
    job.bounces = (uint32_t)params[19];
    job.seed = (uint32_t)params[20];
    job.flags = bb_u32_from_f32(params[21]);
    job.out_rgba = out_rgba;

    // Try optional GPU compute backend (Metal / CUDA / Vulkan) first when requested/auto.
    if (backend_req != BB_BACKEND_CPU) {
        if (bb_gpu_dispatch_pt(&job, backend_req) == 0) {
            return bb_gpu_active_backend_id(backend_req);
        }
    }

    // Automatic multi-threaded CPU fallback (pthreads / Win32 threads).
    int32_t rc = bb_cpu_trace_pt(&job, requested_threads);
    return (rc == 0) ? BB_BACKEND_CPU : rc;
}

// ---------------------------------------------------------------------------
// Fast C median BVH builder for raw indexed meshes (bb_backend_render_mesh_pt)
// ---------------------------------------------------------------------------

typedef struct {
    float *nodes;
    size_t node_count;
    size_t node_cap;
    float *tris;
    int32_t *tri_mats;
    bb_v3 *centroids;
    bb_v3 *bmin;
    bb_v3 *bmax;
} bb_bvh_builder;

static int32_t bb_bvh_alloc_node(bb_bvh_builder *b) {
    if (b->node_count >= b->node_cap) {
        size_t ncap = b->node_cap ? b->node_cap * 2u : 128u;
        float *nn = (float *)realloc(b->nodes, ncap * BB_PT_NODE_FLOATS * sizeof(float));
        if (!nn) return -1;
        b->nodes = nn;
        b->node_cap = ncap;
    }
    return (int32_t)(b->node_count++);
}

static void bb_bvh_swap(bb_bvh_builder *b, size_t i, size_t j) {
    if (i == j) return;
    float tmp_t[BB_PT_TRI_FLOATS];
    memcpy(tmp_t, b->tris + i * BB_PT_TRI_FLOATS, sizeof(tmp_t));
    memcpy(b->tris + i * BB_PT_TRI_FLOATS, b->tris + j * BB_PT_TRI_FLOATS, sizeof(tmp_t));
    memcpy(b->tris + j * BB_PT_TRI_FLOATS, tmp_t, sizeof(tmp_t));

    int32_t tm = b->tri_mats[i]; b->tri_mats[i] = b->tri_mats[j]; b->tri_mats[j] = tm;
    bb_v3 tc = b->centroids[i]; b->centroids[i] = b->centroids[j]; b->centroids[j] = tc;
    bb_v3 tn = b->bmin[i]; b->bmin[i] = b->bmin[j]; b->bmin[j] = tn;
    bb_v3 tx = b->bmax[i]; b->bmax[i] = b->bmax[j]; b->bmax[j] = tx;
}

static int32_t bb_bvh_build(bb_bvh_builder *b, size_t start, size_t count) {
    int32_t ni = bb_bvh_alloc_node(b);
    if (ni < 0) return -1;
    bb_v3 mn = v3(FLT_MAX, FLT_MAX, FLT_MAX);
    bb_v3 mx = v3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (size_t i = start; i < start + count; ++i) {
        mn.x = fminf(mn.x, b->bmin[i].x);
        mn.y = fminf(mn.y, b->bmin[i].y);
        mn.z = fminf(mn.z, b->bmin[i].z);
        mx.x = fmaxf(mx.x, b->bmax[i].x);
        mx.y = fmaxf(mx.y, b->bmax[i].y);
        mx.z = fmaxf(mx.z, b->bmax[i].z);
    }

    if (count <= 4u) {
        float *nd = b->nodes + (size_t)ni * BB_PT_NODE_FLOATS;
        nd[0] = mn.x; nd[1] = mn.y; nd[2] = mn.z;
        nd[3] = bb_f32_from_i32((int32_t)start);
        nd[4] = mx.x; nd[5] = mx.y; nd[6] = mx.z;
        nd[7] = bb_f32_from_i32((int32_t)count);
        return ni;
    }

    float dx = mx.x - mn.x, dy = mx.y - mn.y, dz = mx.z - mn.z;
    int axis = (dx >= dy && dx >= dz) ? 0 : (dy >= dz ? 1 : 2);
    float split = (axis == 0) ? (mn.x + mx.x) * 0.5f : (axis == 1 ? (mn.y + mx.y) * 0.5f : (mn.z + mx.z) * 0.5f);

    size_t mid = start;
    for (size_t i = start; i < start + count; ++i) {
        float c = (axis == 0) ? b->centroids[i].x : (axis == 1 ? b->centroids[i].y : b->centroids[i].z);
        if (c < split) {
            bb_bvh_swap(b, mid, i);
            mid++;
        }
    }
    size_t left_count = mid - start;
    if (left_count == 0u || left_count == count) {
        left_count = count / 2u;
    }

    int32_t left = bb_bvh_build(b, start, left_count);
    int32_t right = bb_bvh_build(b, start + left_count, count - left_count);
    if (left < 0 || right < 0) return -1;

    float *nd = b->nodes + (size_t)ni * BB_PT_NODE_FLOATS;
    nd[0] = mn.x; nd[1] = mn.y; nd[2] = mn.z;
    nd[3] = bb_f32_from_i32(left);
    nd[4] = mx.x; nd[5] = mx.y; nd[6] = mx.z;
    nd[7] = bb_f32_from_i32(-right);
    return ni;
}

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
    if (!positions || !indices || !params || !out_rgba || params_len < BB_PT_PARAM_FLOATS) return -1;
    size_t vcount = pos_len / 3u;
    size_t tcount = idx_len / 3u;
    if (vcount == 0u || tcount == 0u) return -1;
    int has_nrm = (normals != NULL && nrm_len >= vcount * 3u);

    bb_bvh_builder b;
    memset(&b, 0, sizeof(b));
    b.tris = (float *)calloc(tcount * BB_PT_TRI_FLOATS, sizeof(float));
    b.tri_mats = (int32_t *)calloc(tcount, sizeof(int32_t));
    b.centroids = (bb_v3 *)calloc(tcount, sizeof(bb_v3));
    b.bmin = (bb_v3 *)calloc(tcount, sizeof(bb_v3));
    b.bmax = (bb_v3 *)calloc(tcount, sizeof(bb_v3));
    if (!b.tris || !b.tri_mats || !b.centroids || !b.bmin || !b.bmax) {
        free(b.tris); free(b.tri_mats); free(b.centroids); free(b.bmin); free(b.bmax);
        return -2;
    }

    size_t valid_tris = 0;
    for (size_t t = 0; t < tcount; ++t) {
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

        float *dt = b.tris + valid_tris * BB_PT_TRI_FLOATS;
        dt[0] = p0.x; dt[1] = p0.y; dt[2] = p0.z;
        dt[3] = e1.x; dt[4] = e1.y; dt[5] = e1.z;
        dt[6] = e2.x; dt[7] = e2.y; dt[8] = e2.z;
        dt[9] = n0.x; dt[10] = n0.y; dt[11] = n0.z;
        dt[12] = n1.x; dt[13] = n1.y; dt[14] = n1.z;
        dt[15] = n2.x; dt[16] = n2.y; dt[17] = n2.z;
        b.tri_mats[valid_tris] = (tri_mats && t < tri_mats_len) ? tri_mats[t] : 0;
        b.bmin[valid_tris] = v3(fminf(p0.x, fminf(p1.x, p2.x)), fminf(p0.y, fminf(p1.y, p2.y)), fminf(p0.z, fminf(p1.z, p2.z)));
        b.bmax[valid_tris] = v3(fmaxf(p0.x, fmaxf(p1.x, p2.x)), fmaxf(p0.y, fmaxf(p1.y, p2.y)), fmaxf(p0.z, fmaxf(p1.z, p2.z)));
        b.centroids[valid_tris] = v3((p0.x + p1.x + p2.x) * (1.0f / 3.0f), (p0.y + p1.y + p2.y) * (1.0f / 3.0f), (p0.z + p1.z + p2.z) * (1.0f / 3.0f));
        valid_tris++;
    }

    int32_t rc = -1;
    if (valid_tris > 0 && bb_bvh_build(&b, 0, valid_tris) >= 0) {
        rc = bb_backend_trace_pt(
            b.nodes, b.node_count * BB_PT_NODE_FLOATS,
            b.tris, valid_tris * BB_PT_TRI_FLOATS,
            b.tri_mats, valid_tris,
            mats, mats_len,
            NULL, 0,
            NULL, 0,
            params, params_len,
            backend_req, requested_threads,
            out_rgba, out_len
        );
    }

    free(b.nodes);
    free(b.tris);
    free(b.tri_mats);
    free(b.centroids);
    free(b.bmin);
    free(b.bmax);
    return rc;
}
