// Optional CUDA BVH path-tracing kernel for blender-blood (RTX 3070 / sm_86+).
// Compile to PTX with zero host runtime coupling:
//   nvcc -ptx -O3 -arch=sm_86 c/kernels/pt_bvh.cu -o pt_bvh.ptx
// Runtime-loaded via nvcuda.dll / libcuda.so.1 by c/gpu_backend.c.

#include <stdint.h>

#define BB_NODE_FLOATS 8u
#define BB_TRI_FLOATS 24u
#define BB_MAT_FLOATS 12u
#define BB_LIGHT_FLOATS 20u
#define BB_FLAG_TRANSPARENT 1u
#define BB_FLAG_FLOOR 4u
#define BB_PI 3.14159265358979323846f
#define BB_TAU 6.28318530717958647692f

__device__ __forceinline__ float3 v3_make(float x, float y, float z) { float3 r = {x, y, z}; return r; }
__device__ __forceinline__ float3 v3_add(float3 a, float3 b) { return v3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 v3_sub(float3 a, float3 b) { return v3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 v3_mul(float3 a, float3 b) { return v3_make(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float3 v3_scale(float3 a, float s) { return v3_make(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float v3_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 v3_cross(float3 a, float3 b) {
    return v3_make(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float3 v3_norm(float3 a) {
    float l2 = v3_dot(a, a);
    return (l2 > 1.0e-12f) ? v3_scale(a, rsqrtf(l2)) : v3_make(0.0f, 1.0f, 0.0f);
}
__device__ __forceinline__ float clampf_d(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__device__ __forceinline__ float lerpf_d(float a, float b, float t) { return a + (b - a) * t; }

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
__device__ __forceinline__ float rng_f32(uint32_t *state) {
    uint32_t s = (*state = (*state) * 747796405u + 2891336453u);
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return (float)(w >> 8u) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void build_onb(float3 n, float3 *t, float3 *b) {
    float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n.z);
    float d = n.x * n.y * a;
    *t = v3_make(1.0f + sign * n.x * n.x * a, sign * d, -sign * n.x);
    *b = v3_make(d, sign + n.y * n.y * a, -n.y);
}

__device__ __forceinline__ int ray_aabb(float3 ro, float3 inv_d, float3 bmin, float3 bmax, float tmax) {
    float tx0 = (bmin.x - ro.x) * inv_d.x, tx1 = (bmax.x - ro.x) * inv_d.x;
    float ty0 = (bmin.y - ro.y) * inv_d.y, ty1 = (bmax.y - ro.y) * inv_d.y;
    float tz0 = (bmin.z - ro.z) * inv_d.z, tz1 = (bmax.z - ro.z) * inv_d.z;
    float tmin = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
    float thit = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
    return thit >= fmaxf(tmin, 0.0f) && tmin <= tmax;
}

__device__ __forceinline__ int ray_tri(float3 ro, float3 rd, const float *tri, float tmax, float *out_t, float *out_u, float *out_v) {
    float3 p0 = v3_make(tri[0], tri[1], tri[2]);
    float3 e1 = v3_make(tri[3], tri[4], tri[5]);
    float3 e2 = v3_make(tri[6], tri[7], tri[8]);
    float3 h = v3_cross(rd, e2);
    float a = v3_dot(e1, h);
    if (fabsf(a) < 1.0e-7f) return 0;
    float f = 1.0f / a;
    float3 s = v3_sub(ro, p0);
    float u = f * v3_dot(s, h);
    if (u < 0.0f || u > 1.0f) return 0;
    float3 q = v3_cross(s, e1);
    float v = f * v3_dot(rd, q);
    if (v < 0.0f || u + v > 1.0f) return 0;
    float t = f * v3_dot(e2, q);
    if (t > 1.0e-4f && t < tmax) { *out_t = t; *out_u = u; *out_v = v; return 1; }
    return 0;
}

__device__ float3 eval_env(const float *env_rgb, uint32_t env_w, uint32_t env_h, float strength, float rot, float3 dir) {
    float cr = cosf(rot), sr = sinf(rot);
    float3 d = v3_make(dir.x * cr + dir.z * sr, dir.y, -dir.x * sr + dir.z * cr);
    if (env_w > 0u && env_h > 0u) {
        float u = atan2f(d.z, d.x) / BB_TAU + 0.5f;
        float v = acosf(clampf_d(d.y, -1.0f, 1.0f)) / BB_PI;
        u -= floorf(u);
        uint32_t x = (uint32_t)(u * (float)(env_w - 1u));
        uint32_t y = (uint32_t)(clampf_d(v, 0.0f, 1.0f) * (float)(env_h - 1u));
        uint32_t idx = (y * env_w + x) * 3u;
        return v3_make(env_rgb[idx] * strength, env_rgb[idx + 1u] * strength, env_rgb[idx + 2u] * strength);
    }
    float t = clampf_d(d.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 c = v3_make(lerpf_d(0.08f, 0.34f, t), lerpf_d(0.09f, 0.38f, t), lerpf_d(0.12f, 0.46f, t));
    float k = powf(fmaxf(0.0f, v3_dot(d, v3_norm(v3_make(0.55f, 0.78f, 0.42f)))), 20.0f) * 3.8f;
    float f = powf(fmaxf(0.0f, v3_dot(d, v3_norm(v3_make(-0.72f, 0.35f, 0.58f)))), 10.0f) * 1.4f;
    float r = powf(fmaxf(0.0f, v3_dot(d, v3_norm(v3_make(-0.20f, 0.45f, -0.87f)))), 28.0f) * 2.8f;
    c = v3_add(c, v3_make(k * 1.06f + f * 0.72f + r * 0.78f,
                          k * 0.99f + f * 0.86f + r * 0.88f,
                          k * 0.91f + f * 1.12f + r * 1.08f));
    return v3_scale(c, strength);
}

__device__ __forceinline__ uint8_t lin_to_srgb_u8(float x) {
    x = clampf_d(x, 0.0f, 1.0f);
    float s = (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
    int v = (int)(s * 255.0f + 0.5f);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

extern "C" __global__ void bb_pt_bvh_kernel(
    const float *nodes, uint32_t node_count,
    const float *tris, const int32_t *tri_mats, uint32_t tri_count,
    const float *mats, uint32_t mat_count,
    const float *lights, uint32_t light_count,
    const float *env_rgb, const float *params,
    uint32_t width, uint32_t height, uint32_t samples, uint32_t bounces,
    uint32_t seed, uint32_t flags,
    uint8_t *out_rgba
) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float3 eye = v3_make(params[0], params[1], params[2]);
    float fov = params[3] > 1.0f ? params[3] : 38.0f;
    float3 target = v3_make(params[4], params[5], params[6]);
    float exposure = params[7] > 0.0f ? params[7] : 1.0f;
    float3 up = v3_make(params[8], params[9], params[10]);
    if (v3_dot(up, up) < 1.0e-6f) up = v3_make(0.0f, 1.0f, 0.0f);
    float env_strength = params[11] > 0.0f ? params[11] : 1.0f;
    float env_rot = params[12];
    float floor_y = params[13];
    float floor_r = clampf_d(params[14], 0.04f, 1.0f);
    float floor_refl = clampf_d(params[15], 0.0f, 1.0f);
    uint32_t env_w = (uint32_t)params[22];
    uint32_t env_h = (uint32_t)params[23];

    float3 fwd = v3_norm(v3_sub(target, eye));
    float3 right = v3_norm(v3_cross(fwd, up));
    float3 cup = v3_cross(right, fwd);
    float tan_half = tanf(fov * BB_PI / 360.0f);
    float aspect = (float)width / (float)height;

    uint32_t spp = samples == 0u ? 1u : samples;
    uint32_t max_b = bounces == 0u ? 1u : (bounces > 8u ? 8u : bounces);
    uint32_t rng = hash_u32(x * 1973u ^ y * 9277u ^ seed * 26699u ^ 0x9e3779b9u);

    float3 acc = v3_make(0.0f, 0.0f, 0.0f);
    float alpha_acc = 0.0f;
    int transparent = (flags & BB_FLAG_TRANSPARENT) != 0u;
    int use_floor = (flags & BB_FLAG_FLOOR) != 0u;

    for (uint32_t s = 0; s < spp; ++s) {
        float ndc_x = (((float)x + rng_f32(&rng)) / (float)width) * 2.0f - 1.0f;
        float ndc_y = 1.0f - (((float)y + rng_f32(&rng)) / (float)height) * 2.0f;
        float3 ro = eye;
        float3 rd = v3_norm(v3_add(fwd, v3_add(v3_scale(right, ndc_x * aspect * tan_half), v3_scale(cup, ndc_y * tan_half))));
        float3 throughput = v3_make(1.0f, 1.0f, 1.0f);
        float3 rad = v3_make(0.0f, 0.0f, 0.0f);
        float a_sample = 1.0f;

        for (uint32_t b = 0; b < max_b; ++b) {
            float hit_t = 1.0e20f, hit_u = 0.0f, hit_v = 0.0f;
            int32_t hit_tri = -1;
            int is_floor = 0;

            if (node_count > 0u && tri_count > 0u) {
                float3 inv_d = v3_make(
                    fabsf(rd.x) > 1.0e-9f ? 1.0f / rd.x : 1.0e9f,
                    fabsf(rd.y) > 1.0e-9f ? 1.0f / rd.y : 1.0e9f,
                    fabsf(rd.z) > 1.0e-9f ? 1.0f / rd.z : 1.0e9f
                );
                int32_t stack[64];
                int sp = 0;
                stack[sp++] = 0;
                while (sp > 0) {
                    int32_t ni = stack[--sp];
                    if (ni < 0 || (uint32_t)ni >= node_count) continue;
                    const float *nd = nodes + (uint32_t)ni * BB_NODE_FLOATS;
                    if (!ray_aabb(ro, inv_d, v3_make(nd[0], nd[1], nd[2]), v3_make(nd[4], nd[5], nd[6]), hit_t)) continue;
                    int32_t lf = __float_as_int(nd[3]);
                    int32_t rc = __float_as_int(nd[7]);
                    if (rc > 0) {
                        for (int32_t ti = lf; ti < lf + rc && (uint32_t)ti < tri_count; ++ti) {
                            float tt, uu, vv;
                            if (ray_tri(ro, rd, tris + (uint32_t)ti * BB_TRI_FLOATS, hit_t, &tt, &uu, &vv)) {
                                hit_t = tt; hit_u = uu; hit_v = vv; hit_tri = ti;
                            }
                        }
                    } else if (sp + 2 < 64) {
                        stack[sp++] = -rc;
                        stack[sp++] = lf;
                    }
                }
            }

            if (use_floor && fabsf(rd.y) > 1.0e-6f) {
                float tf = (floor_y - ro.y) / rd.y;
                if (tf > 1.0e-4f && tf < hit_t) {
                    float3 fp = v3_add(ro, v3_scale(rd, tf));
                    if (fp.x * fp.x + fp.z * fp.z < 10000.0f) {
                        hit_t = tf; hit_tri = -1; is_floor = 1;
                    }
                }
            }

            if (hit_tri < 0 && !is_floor) {
                if (b == 0u && transparent) { a_sample = 0.0f; break; }
                rad = v3_add(rad, v3_mul(throughput, eval_env(env_rgb, env_w, env_h, env_strength, env_rot, rd)));
                break;
            }

            float3 hit_p = v3_add(ro, v3_scale(rd, hit_t));
            float3 n = v3_make(0.0f, 1.0f, 0.0f);
            float3 base = v3_make(0.76f, 0.78f, 0.82f);
            float met = 0.08f, rough = 0.42f;
            float3 em = v3_make(0.0f, 0.0f, 0.0f);
            if (is_floor) {
                base = v3_make(0.11f, 0.12f, 0.15f);
                rough = floor_r;
                met = floor_refl * 0.65f;
            } else {
                const float *tri = tris + (uint32_t)hit_tri * BB_TRI_FLOATS;
                float w = 1.0f - hit_u - hit_v;
                n = v3_add(v3_add(v3_scale(v3_make(tri[9], tri[10], tri[11]), w),
                                  v3_scale(v3_make(tri[12], tri[13], tri[14]), hit_u)),
                           v3_scale(v3_make(tri[15], tri[16], tri[17]), hit_v));
                if (v3_dot(n, n) < 1.0e-8f) n = v3_cross(v3_make(tri[3], tri[4], tri[5]), v3_make(tri[6], tri[7], tri[8]));
                n = v3_norm(n);
                if (v3_dot(n, rd) > 0.0f) n = v3_scale(n, -1.0f);
                int32_t mi = tri_mats[hit_tri];
                if (mi >= 0 && (uint32_t)mi < mat_count) {
                    const float *m = mats + (uint32_t)mi * BB_MAT_FLOATS;
                    base = v3_make(m[0], m[1], m[2]);
                    met = clampf_d(m[4], 0.0f, 1.0f);
                    rough = clampf_d(m[5], 0.04f, 1.0f);
                    em = v3_make(m[8], m[9], m[10]);
                }
            }
            rad = v3_add(rad, v3_mul(throughput, em));
            (void)lights; (void)light_count;

            float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
            float3 t_b, b_b;
            build_onb(n, &t_b, &b_b);
            float r_d = sqrtf(u1), phi = BB_TAU * u2;
            float3 next_rd = v3_norm(v3_add(v3_add(v3_scale(t_b, r_d * cosf(phi)), v3_scale(b_b, r_d * sinf(phi))),
                                            v3_scale(n, sqrtf(fmaxf(0.0f, 1.0f - u1)))));
            throughput = v3_mul(throughput, v3_scale(base, lerpf_d(1.0f, 0.9f, met)));
            ro = v3_add(hit_p, v3_scale(n, 0.002f));
            rd = next_rd;
            (void)rough;
        }
        acc = v3_add(acc, v3_scale(rad, exposure));
        alpha_acc += a_sample;
    }

    float inv = 1.0f / (float)spp;
    float3 c = v3_scale(acc, inv);
    // ACES filmic
    c.x = clampf_d((c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f), 0.0f, 1.0f);
    c.y = clampf_d((c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f), 0.0f, 1.0f);
    c.z = clampf_d((c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f), 0.0f, 1.0f);
    uint32_t pi = (y * width + x) * 4u;
    out_rgba[pi] = lin_to_srgb_u8(c.x);
    out_rgba[pi + 1u] = lin_to_srgb_u8(c.y);
    out_rgba[pi + 2u] = lin_to_srgb_u8(c.z);
    out_rgba[pi + 3u] = (uint8_t)clampf_d(alpha_acc * inv * 255.0f + 0.5f, 0.0f, 255.0f);
}
