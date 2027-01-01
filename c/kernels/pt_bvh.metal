// Native Apple Silicon Metal compute path-tracing kernel for blender-blood.
// Matches the exact flat buffer ABI defined in c/render_mt.h:
//   node   = 8  x float (32 bytes): min.xyz, left_or_first(i32), max.xyz, right_or_count(i32)
//   tri    = 24 x float (96 bytes): p0.xyz, e1.xyz, e2.xyz, n0.xyz, n1.xyz, n2.xyz, uv0.xy, uv1.xy, uv2.xy
//   mat    = 16 x float (64 bytes): base_color.rgba, metallic, roughness, coat_weight, coat_roughness,
//                                    emissive.rgb, tex_idx, alpha_mode, alpha_cutoff, transmission, ior
//   light  = 20 x float (80 bytes): pos.xyz, half_w, dir.xyz, half_h, u.xyz, intensity, v.xyz, color.rgb, spot_outer_cos, spot_inner_cos
//   params = 32 x float (128 bytes): eye, fov, target, exposure, up, env_strength, env_rot, floor_y,
//                                    floor_rough, floor_refl, w, h, samples, bounces, seed, flags, env_w, env_h,
//                                    bg_rgb, aperture, focus_dist, cam_roll_rad, vol_density, reserved
//
// Embedded into c/kernels/pt_bvh_metal_src.h and runtime-compiled via Metal
// so the single binary has zero external shader file dependencies.

#include <metal_stdlib>
using namespace metal;

#ifdef BB_ENABLE_HWRT
#include <metal_raytracing>
using namespace metal::raytracing;
#endif

constant uint BB_PT_NODE_FLOATS  = 8u;
constant uint BB_PT_TRI_FLOATS   = 24u;
constant uint BB_PT_MAT_FLOATS   = 16u;
constant uint BB_PT_LIGHT_FLOATS = 20u;
constant uint BB_PT_TEX_META_INTS = 4u; // byte_offset, width, height, flags

constant uint BB_PT_FLAG_TRANSPARENT = 1u;
constant uint BB_PT_FLAG_DENOISE     = 2u;
constant uint BB_PT_FLAG_FLOOR       = 4u;
constant uint BB_PT_FLAG_SVGF        = 8u;
// Note: bit 16 (BB_PT_FLAG_SVGF_RESET) is passed to SVGF via bb_svgf_uniforms.reset.

constant uint BB_TEX_FLAG_RGB8   = 1u;
constant uint BB_TEX_FLAG_LINEAR = 2u;
constant uint BB_TEX_FLAG_FLIP_V = 4u;

constant float BB_PI  = 3.14159265358979323846f;
constant float BB_TAU = 6.28318530717958647692f;

struct bb_pt_uniforms {
    uint node_count;
    uint tri_count;
    uint mat_count;
    uint light_count;
    uint width;
    uint height;
    uint samples;
    uint bounces;
    uint seed;
    uint flags;
    uint env_w;
    uint env_h;
    uint tex_count;
    uint tex_data_bytes;
    uint pad1;
    uint pad2;
};

struct bb_hit {
    float t;
    float u;
    float v;
    int tri_idx;
    int is_floor;
    float3 pos;
    float3 nrm;
    float2 uv;
};

struct bb_primary_aov {
    float3 albedo;
    float3 normal;
    float3 world_pos;
    float depth;
    float valid;
};

struct bb_svgf_uniforms {
    uint width;
    uint height;
    uint reset;
    uint step;
    float4 prev_vp_r0;
    float4 prev_vp_r1;
    float4 prev_vp_r2;
    float4 prev_eye_fov;
    float4 cur_eye_fov;
    float4 prev_fwd;
    float4 cur_fwd;
    float alpha_min;
    float depth_thresh;
    float normal_thresh;
    float pad0;
};

static inline uint bb_hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline float bb_rng_f32(thread uint &state) {
    uint s = (state = state * 747796405u + 2891336453u);
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return float(w >> 8u) * (1.0f / 16777216.0f);
}

static inline float3 bb_norm(float3 a) {
    float l2 = dot(a, a);
    if (l2 <= 1.0e-12f) return float3(0.0f, 1.0f, 0.0f);
    return a * rsqrt(l2);
}

static inline void bb_onb(float3 n, thread float3 &t, thread float3 &b) {
    float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n.z);
    float d = n.x * n.y * a;
    t = float3(1.0f + sign * n.x * n.x * a, sign * d, -sign * n.x);
    b = float3(d, sign + n.y * n.y * a, -n.y);
}

static inline float3 bb_sample_cos_hemi(float3 n, float u1, float u2) {
    float r = sqrt(u1);
    float phi = BB_TAU * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u1));
    float3 t, b;
    bb_onb(n, t, b);
    return bb_norm(t * x + b * y + n * z);
}

static inline float3 bb_sample_ggx_half(float3 n, float alpha, float u1, float u2) {
    float a2 = alpha * alpha;
    float cos_t = sqrt(max(0.0f, (1.0f - u1) / (1.0f + (a2 - 1.0f) * u1)));
    float sin_t = sqrt(max(0.0f, 1.0f - cos_t * cos_t));
    float phi = BB_TAU * u2;
    float3 t, b;
    bb_onb(n, t, b);
    return bb_norm(t * (sin_t * cos(phi)) + b * (sin_t * sin(phi)) + n * cos_t);
}

static inline float3 bb_aces(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

static inline uchar bb_lin_to_srgb_u8(float x) {
    x = clamp(x, 0.0f, 1.0f);
    float s = (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * pow(max(x, 0.0f), 1.0f / 2.4f) - 0.055f);
    int v = int(s * 255.0f + 0.5f);
    return uchar(clamp(v, 0, 255));
}

static inline float bb_srgb_to_lin(float c) {
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : pow(max((c + 0.055f) * (1.0f / 1.055f), 0.0f), 2.4f);
}

static inline void bb_unpack_mat_tex_indices(float raw, thread int &out_albedo, thread int &out_rough) {
    if (raw < 0.0f) {
        out_albedo = -1;
        out_rough = -1;
        return;
    }
    if (raw < 65536.0f) {
        out_albedo = int(raw);
        out_rough = -1;
        return;
    }
    uint code = uint(raw - 65536.0f + 0.5f);
    uint ap1 = code & 0x7FFu;
    uint rp1 = (code >> 11u) & 0x7FFu;
    out_albedo = (ap1 == 0u) ? -1 : int(ap1 - 1u);
    out_rough  = (rp1 == 0u) ? -1 : int(rp1 - 1u);
}

static inline float4 bb_tex_fetch_rgba(
    device const uchar *tex_data,
    uint byte_offset,
    uint tw,
    uint bpp,
    uint px,
    uint py,
    bool is_linear
) {
    uint idx = byte_offset + (py * tw + px) * bpp;
    float r = float(tex_data[idx]) * (1.0f / 255.0f);
    float g = float(tex_data[idx + 1u]) * (1.0f / 255.0f);
    float b = float(tex_data[idx + 2u]) * (1.0f / 255.0f);
    float a = (bpp >= 4u) ? (float(tex_data[idx + 3u]) * (1.0f / 255.0f)) : 1.0f;
    if (is_linear) {
        return float4(r, g, b, a);
    }
    return float4(bb_srgb_to_lin(r), bb_srgb_to_lin(g), bb_srgb_to_lin(b), a);
}

static inline float4 bb_sample_tex_bilinear_rgba(
    device const uchar *tex_data,
    uint tex_data_bytes,
    device const uint *tex_meta,
    uint tex_count,
    int tex_idx,
    float2 uv,
    bool force_linear
) {
    if (tex_idx < 0 || uint(tex_idx) >= tex_count) {
        return float4(1.0f);
    }
    uint base_m = uint(tex_idx) * BB_PT_TEX_META_INTS;
    uint byte_offset = tex_meta[base_m];
    uint tw = tex_meta[base_m + 1u];
    uint th = tex_meta[base_m + 2u];
    uint flags = tex_meta[base_m + 3u];
    if (tw == 0u || th == 0u) return float4(1.0f);
    uint bpp = ((flags & BB_TEX_FLAG_RGB8) != 0u) ? 3u : 4u;
    uint tex_bytes = tw * th * bpp;
    if (byte_offset > tex_data_bytes || tex_bytes > tex_data_bytes - byte_offset) {
        return float4(1.0f);
    }

    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    if ((flags & BB_TEX_FLAG_FLIP_V) != 0u) v = 1.0f - v;

    float fx = u * float(tw) - 0.5f;
    float fy = v * float(th) - 0.5f;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    int itw = int(tw);
    int ith = int(th);
    uint ix0 = uint(((x0 % itw) + itw) % itw);
    uint iy0 = uint(((y0 % ith) + ith) % ith);
    uint ix1 = (ix0 + 1u < tw) ? (ix0 + 1u) : 0u;
    uint iy1 = (iy0 + 1u < th) ? (iy0 + 1u) : 0u;

    bool is_linear = force_linear || ((flags & BB_TEX_FLAG_LINEAR) != 0u);
    float4 c00 = bb_tex_fetch_rgba(tex_data, byte_offset, tw, bpp, ix0, iy0, is_linear);
    float4 c10 = bb_tex_fetch_rgba(tex_data, byte_offset, tw, bpp, ix1, iy0, is_linear);
    float4 c01 = bb_tex_fetch_rgba(tex_data, byte_offset, tw, bpp, ix0, iy1, is_linear);
    float4 c11 = bb_tex_fetch_rgba(tex_data, byte_offset, tw, bpp, ix1, iy1, is_linear);
    float4 cx0 = mix(c00, c10, tx);
    float4 cx1 = mix(c01, c11, tx);
    return mix(cx0, cx1, ty);
}

static inline float3 bb_sample_tex_bilinear(
    device const uchar *tex_data,
    uint tex_data_bytes,
    device const uint *tex_meta,
    uint tex_count,
    int tex_idx,
    float2 uv,
    bool force_linear
) {
    return bb_sample_tex_bilinear_rgba(tex_data, tex_data_bytes, tex_meta, tex_count, tex_idx, uv, force_linear).xyz;
}

static inline float3 bb_eval_env(
    device const float *env_rgb,
    device const float *params,
    uint env_w,
    uint env_h,
    float3 dir
) {
    float rot = params[12];
    float cr = cos(rot);
    float sr = sin(rot);
    float3 d = float3(dir.x * cr + dir.z * sr, dir.y, -dir.x * sr + dir.z * cr);
    float strength = params[11];
    if (strength <= 0.0f) strength = 1.0f;

    if (env_w > 0u && env_h > 0u) {
        float u = atan2(d.z, d.x) / BB_TAU + 0.5f;
        float v = acos(clamp(d.y, -1.0f, 1.0f)) / BB_PI;
        u = u - floor(u);
        uint x = min(uint(u * float(env_w - 1u)), env_w - 1u);
        uint y = min(uint(clamp(v, 0.0f, 1.0f) * float(env_h - 1u)), env_h - 1u);
        uint idx = (y * env_w + x) * 3u;
        return float3(env_rgb[idx], env_rgb[idx + 1u], env_rgb[idx + 2u]) * strength;
    }

    float t = clamp(d.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 c = float3(mix(0.08f, 0.34f, t), mix(0.09f, 0.38f, t), mix(0.12f, 0.46f, t));
    float3 key_d  = bb_norm(float3( 0.55f, 0.78f,  0.42f));
    float3 fill_d = bb_norm(float3(-0.72f, 0.35f,  0.58f));
    float3 rim_d  = bb_norm(float3(-0.20f, 0.45f, -0.87f));
    float k = pow(max(0.0f, dot(d, key_d)),  20.0f) * 3.8f;
    float f = pow(max(0.0f, dot(d, fill_d)), 10.0f) * 1.4f;
    float r = pow(max(0.0f, dot(d, rim_d)),  28.0f) * 2.8f;
    c += float3(k * 1.06f, k * 0.99f, k * 0.91f);
    c += float3(f * 0.72f, f * 0.86f, f * 1.12f);
    c += float3(r * 0.78f, r * 0.88f, r * 1.08f);
    return c * strength;
}

static inline bool bb_ray_aabb_t(float3 ro, float3 inv_d, float3 bmin, float3 bmax, float tmax, thread float &out_tmin) {
    float tx0 = (bmin.x - ro.x) * inv_d.x;
    float tx1 = (bmax.x - ro.x) * inv_d.x;
    float tmin = min(tx0, tx1);
    float thit = max(tx0, tx1);

    float ty0 = (bmin.y - ro.y) * inv_d.y;
    float ty1 = (bmax.y - ro.y) * inv_d.y;
    tmin = max(tmin, min(ty0, ty1));
    thit = min(thit, max(ty0, ty1));

    float tz0 = (bmin.z - ro.z) * inv_d.z;
    float tz1 = (bmax.z - ro.z) * inv_d.z;
    tmin = max(tmin, min(tz0, tz1));
    thit = min(thit, max(tz0, tz1));

    out_tmin = tmin;
    return thit >= max(tmin, 0.0f) && tmin <= tmax;
}

static inline int bb_decode_right_child(int rc) {
    uint bits = as_type<uint>(rc);
    if ((bits & 0xC0000000u) == 0x80000000u) {
        return int(bits & 0x3FFFFFFFu);
    }
    return -rc;
}

static inline bool bb_ray_tri(
    float3 ro,
    float3 rd,
    device const float *tri,
    float tmax,
    thread float &out_t,
    thread float &out_u,
    thread float &out_v
) {
    float3 p0 = float3(tri[0], tri[1], tri[2]);
    float3 e1 = float3(tri[3], tri[4], tri[5]);
    float3 e2 = float3(tri[6], tri[7], tri[8]);
    float3 h = cross(rd, e2);
    float a = dot(e1, h);
    if (fabs(a) < 1.0e-10f) return false;
    float f = 1.0f / a;
    float3 s = ro - p0;
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;
    float3 q = cross(s, e1);
    float v = f * dot(rd, q);
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = f * dot(e2, q);
    if (t > 1.0e-4f && t < tmax) {
        out_t = t;
        out_u = u;
        out_v = v;
        return true;
    }
    return false;
}

static inline bool bb_finalize_hit(
    device const float *tris,
    device const float *params,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    thread bb_hit &hit,
    bool allow_floor = true
) {
    if (allow_floor && (u.flags & BB_PT_FLAG_FLOOR) != 0u) {
        float floor_y = params[13];
        if (fabs(rd.y) > 1.0e-6f) {
            float tf = (floor_y - ro.y) / rd.y;
            if (tf > 1.0e-4f && tf < hit.t) {
                float3 fp = ro + rd * tf;
                float r2 = fp.x * fp.x + fp.z * fp.z;
                if (r2 < 10000.0f) {
                    hit.t = tf;
                    hit.tri_idx = -1;
                    hit.is_floor = 1;
                    hit.pos = fp;
                    hit.nrm = float3(0.0f, 1.0f, 0.0f);
                    hit.uv = float2(0.0f);
                }
            }
        }
    }

    if (hit.tri_idx >= 0) {
        device const float *tri = tris + uint(hit.tri_idx) * BB_PT_TRI_FLOATS;
        float w = 1.0f - hit.u - hit.v;
        hit.pos = ro + rd * hit.t;
        float3 n0 = float3(tri[9],  tri[10], tri[11]);
        float3 n1 = float3(tri[12], tri[13], tri[14]);
        float3 n2 = float3(tri[15], tri[16], tri[17]);
        float3 n = n0 * w + n1 * hit.u + n2 * hit.v;
        if (dot(n, n) < 1.0e-8f) {
            n = cross(float3(tri[3], tri[4], tri[5]), float3(tri[6], tri[7], tri[8]));
        }
        hit.nrm = bb_norm(n);
        if (dot(hit.nrm, rd) > 0.0f) hit.nrm = -hit.nrm;
        float2 uv0 = float2(tri[18], tri[19]);
        float2 uv1 = float2(tri[20], tri[21]);
        float2 uv2 = float2(tri[22], tri[23]);
        hit.uv = uv0 * w + uv1 * hit.u + uv2 * hit.v;
        return true;
    }
    return hit.is_floor != 0;
}

static inline bool bb_trace_closest(
    device const float *nodes,
    device const float *tris,
    device const float *params,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    float tmax,
    thread bb_hit &hit,
    bool allow_floor = true
) {
    hit.t = tmax;
    hit.u = 0.0f;
    hit.v = 0.0f;
    hit.tri_idx = -1;
    hit.is_floor = 0;

    if (u.node_count > 0u && u.tri_count > 0u) {
        float3 inv_d = float3(
            fabs(rd.x) > 1.0e-9f ? (1.0f / rd.x) : 1.0e9f,
            fabs(rd.y) > 1.0e-9f ? (1.0f / rd.y) : 1.0e9f,
            fabs(rd.z) > 1.0e-9f ? (1.0f / rd.z) : 1.0e9f
        );
        int stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int ni = stack[--sp];
            if (ni < 0 || uint(ni) >= u.node_count) continue;
            device const float *nd = nodes + uint(ni) * BB_PT_NODE_FLOATS;
            float tmin_box = 0.0f;
            if (!bb_ray_aabb_t(ro, inv_d, float3(nd[0], nd[1], nd[2]), float3(nd[4], nd[5], nd[6]), hit.t, tmin_box)) {
                continue;
            }
            int lf = as_type<int>(nd[3]);
            int rc = as_type<int>(nd[7]);
            if (rc > 0) {
                int end = lf + rc;
                for (int ti = lf; ti < end && uint(ti) < u.tri_count; ++ti) {
                    float tt, uu, vv;
                    if (bb_ray_tri(ro, rd, tris + uint(ti) * BB_PT_TRI_FLOATS, hit.t, tt, uu, vv)) {
                        hit.t = tt;
                        hit.u = uu;
                        hit.v = vv;
                        hit.tri_idx = ti;
                    }
                }
            } else {
                int right = bb_decode_right_child(rc);
                if (lf >= 0 && uint(lf) < u.node_count && right >= 0 && uint(right) < u.node_count) {
                    device const float *nl = nodes + uint(lf) * BB_PT_NODE_FLOATS;
                    device const float *nr = nodes + uint(right) * BB_PT_NODE_FLOATS;
                    float tl = 0.0f, tr = 0.0f;
                    bool hl = bb_ray_aabb_t(ro, inv_d, float3(nl[0], nl[1], nl[2]), float3(nl[4], nl[5], nl[6]), hit.t, tl);
                    bool hr = bb_ray_aabb_t(ro, inv_d, float3(nr[0], nr[1], nr[2]), float3(nr[4], nr[5], nr[6]), hit.t, tr);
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
                    if (right >= 0 && uint(right) < u.node_count && sp + 1 < 64) stack[sp++] = right;
                    if (lf >= 0 && uint(lf) < u.node_count && sp + 1 < 64) stack[sp++] = lf;
                }
            }
        }
    }

    return bb_finalize_hit(tris, params, u, ro, rd, hit, allow_floor);
}

static inline bool bb_trace_occluded(
    device const float *nodes,
    device const float *tris,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    float tmax
) {
    if (u.node_count == 0u || u.tri_count == 0u) return false;
    float3 inv_d = float3(
        fabs(rd.x) > 1.0e-9f ? (1.0f / rd.x) : 1.0e9f,
        fabs(rd.y) > 1.0e-9f ? (1.0f / rd.y) : 1.0e9f,
        fabs(rd.z) > 1.0e-9f ? (1.0f / rd.z) : 1.0e9f
    );
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int ni = stack[--sp];
        if (ni < 0 || uint(ni) >= u.node_count) continue;
        device const float *nd = nodes + uint(ni) * BB_PT_NODE_FLOATS;
        float tmin_box = 0.0f;
        if (!bb_ray_aabb_t(ro, inv_d, float3(nd[0], nd[1], nd[2]), float3(nd[4], nd[5], nd[6]), tmax, tmin_box)) {
            continue;
        }
        int lf = as_type<int>(nd[3]);
        int rc = as_type<int>(nd[7]);
        if (rc > 0) {
            int end = lf + rc;
            for (int ti = lf; ti < end && uint(ti) < u.tri_count; ++ti) {
                float tt, uu, vv;
                if (bb_ray_tri(ro, rd, tris + uint(ti) * BB_PT_TRI_FLOATS, tmax, tt, uu, vv)) {
                    return true;
                }
            }
        } else {
            int right = bb_decode_right_child(rc);
            if (right >= 0 && uint(right) < u.node_count && sp + 1 < 64) stack[sp++] = right;
            if (lf >= 0 && uint(lf) < u.node_count && sp + 1 < 64) stack[sp++] = lf;
        }
    }
    return false;
}

#ifdef BB_ENABLE_HWRT
static inline bool bb_trace_closest_hw(
    instance_acceleration_structure tlas,
    device const float *tris,
    device const float *params,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    float tmax,
    thread bb_hit &hit,
    bool allow_floor = true
) {
    hit.t = tmax;
    hit.u = 0.0f;
    hit.v = 0.0f;
    hit.tri_idx = -1;
    hit.is_floor = 0;

    if (u.tri_count > 0u) {
        ray r;
        r.origin = ro;
        r.direction = rd;
        r.min_distance = 1.0e-4f;
        r.max_distance = tmax;

        intersector<triangle_data, instancing> inter;
        inter.assume_geometry_type(geometry_type::triangle);
        inter.force_opacity(forced_opacity::opaque);
        auto res = inter.intersect(r, tlas, 0xFFu);
        if (res.type == intersection_type::triangle && res.distance > 1.0e-4f && res.distance < hit.t) {
            hit.t = res.distance;
            hit.u = res.triangle_barycentric_coord.x;
            hit.v = res.triangle_barycentric_coord.y;
            hit.tri_idx = int(res.primitive_id);
        }
    }

    return bb_finalize_hit(tris, params, u, ro, rd, hit, allow_floor);
}

static inline bool bb_trace_occluded_hw(
    instance_acceleration_structure tlas,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    float tmax
) {
    if (u.tri_count == 0u || tmax <= 1.0e-4f) return false;
    ray r;
    r.origin = ro;
    r.direction = rd;
    r.min_distance = 1.0e-4f;
    r.max_distance = tmax;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(true);
    auto res = inter.intersect(r, tlas, 0xFFu);
    return res.type != intersection_type::none;
}
#endif

static inline float3 bb_eval_brdf_ggx(
    float3 n,
    float3 v,
    float3 wi,
    float3 base,
    float metallic,
    float roughness,
    float3 f0,
    float coat_weight,
    float coat_roughness
) {
    float ndotv = clamp(dot(n, v), 0.001f, 1.0f);
    float ndotl = clamp(dot(n, wi), 0.001f, 1.0f);
    float3 h = bb_norm(v + wi);
    float ndoth = clamp(dot(n, h), 0.0f, 1.0f);
    float vdoth = clamp(dot(v, h), 0.0f, 1.0f);

    float a = roughness * roughness;
    float a2 = a * a;
    float dd = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    float D = a2 / (BB_PI * dd * dd + 1.0e-7f);
    float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
    float G = (ndotv / (ndotv * (1.0f - k) + k)) * (ndotl / (ndotl * (1.0f - k) + k + 1.0e-7f));
    float fr = pow(max(1.0f - vdoth, 0.0f), 5.0f);
    float3 F = f0 + (1.0f - f0) * fr;
    float3 spec = F * ((D * G) / (4.0f * ndotv * ndotl + 1.0e-5f));
    float3 diff = base * ((1.0f - metallic) / BB_PI);

    if (coat_weight > 0.001f) {
        float cr = clamp(coat_roughness, 0.04f, 1.0f);
        float ca = cr * cr;
        float ca2 = ca * ca;
        float cdd = ndoth * ndoth * (ca2 - 1.0f) + 1.0f;
        float cD = ca2 / (BB_PI * cdd * cdd + 1.0e-7f);
        float ck = (cr + 1.0f) * (cr + 1.0f) * 0.125f;
        float cG = (ndotv / (ndotv * (1.0f - ck) + ck)) * (ndotl / (ndotl * (1.0f - ck) + ck + 1.0e-7f));
        float cF = 0.04f + 0.96f * fr;
        float coat_spec = coat_weight * cF * (cD * cG) / (4.0f * ndotv * ndotl + 1.0e-5f);
        spec += float3(coat_spec);
    }

    return diff + spec;
}

static inline void bb_eval_hit_material(
    thread const bb_hit &hit,
    device const int *tri_mats,
    device const float *mats,
    device const float *params,
    device const uchar *tex_data,
    device const uint *tex_meta,
    constant bb_pt_uniforms &u,
    thread float3 &base,
    thread float &opacity,
    thread float &tex_alpha,
    thread float &metallic,
    thread float &roughness,
    thread float &coat_weight,
    thread float &coat_roughness,
    thread float3 &emissive,
    thread int &alpha_mode,
    thread float &alpha_cutoff,
    thread float &transmission,
    thread float &ior
) {
    base = float3(0.76f, 0.78f, 0.82f);
    opacity = 1.0f;
    tex_alpha = 1.0f;
    metallic = 0.08f;
    roughness = 0.42f;
    coat_weight = 0.0f;
    coat_roughness = 0.08f;
    emissive = float3(0.0f);
    alpha_mode = 0;
    alpha_cutoff = 0.5f;
    transmission = 0.0f;
    ior = 1.5f;

    if (hit.is_floor != 0) {
        base = float3(0.11f, 0.12f, 0.15f);
        metallic = 0.0f;
        roughness = clamp(params[14], 0.04f, 1.0f);
        float refl = clamp(params[15], 0.0f, 1.0f);
        if (refl > 0.01f) metallic = refl * 0.65f;
    } else {
        int mi = (u.mat_count > 0u) ? tri_mats[hit.tri_idx] : -1;
        if (mi >= 0 && uint(mi) < u.mat_count) {
            device const float *m = mats + uint(mi) * BB_PT_MAT_FLOATS;
            base = float3(m[0], m[1], m[2]);
            opacity = clamp(m[3], 0.0f, 1.0f);
            metallic = clamp(m[4], 0.0f, 1.0f);
            roughness = clamp(m[5], 0.04f, 1.0f);
            coat_weight = clamp(m[6], 0.0f, 1.0f);
            coat_roughness = clamp(m[7], 0.04f, 1.0f);
            emissive = float3(m[8], m[9], m[10]);
            alpha_mode = int(m[12] + 0.5f);
            alpha_cutoff = clamp(m[13], 0.0f, 1.0f);
            transmission = clamp(m[14], 0.0f, 1.0f);
            ior = clamp(m[15] > 0.0f ? m[15] : 1.5f, 1.0f, 4.0f);
            int albedo_tex = -1;
            int rough_tex = -1;
            bb_unpack_mat_tex_indices(m[11], albedo_tex, rough_tex);
            if (u.tex_count > 0u) {
                if (albedo_tex >= 0) {
                    float4 tc = bb_sample_tex_bilinear_rgba(tex_data, u.tex_data_bytes, tex_meta, u.tex_count, albedo_tex, hit.uv, false);
                    base *= tc.xyz;
                    tex_alpha = tc.w;
                }
                if (rough_tex >= 0) {
                    float3 rsample = bb_sample_tex_bilinear(tex_data, u.tex_data_bytes, tex_meta, u.tex_count, rough_tex, hit.uv, true);
                    roughness = clamp(roughness * rsample.y, 0.04f, 1.0f);
                }
            }
        }
    }
}

static inline bool bb_shadow_step_transmittance(
    thread const bb_hit &hit,
    device const int *tri_mats,
    device const float *mats,
    device const uchar *tex_data,
    device const uint *tex_meta,
    constant bb_pt_uniforms &u,
    thread float3 &trans
) {
    int mi = (u.mat_count > 0u) ? tri_mats[hit.tri_idx] : -1;
    if (mi < 0 || uint(mi) >= u.mat_count) {
        trans = float3(0.0f);
        return false;
    }
    device const float *m = mats + uint(mi) * BB_PT_MAT_FLOATS;
    int alpha_mode = int(m[12] + 0.5f);
    float alpha_cutoff = clamp(m[13], 0.0f, 1.0f);
    float transmission = clamp(m[14], 0.0f, 1.0f);
    if (alpha_mode == 0 && transmission <= 0.01f) {
        trans = float3(0.0f);
        return false;
    }
    float3 base = float3(m[0], m[1], m[2]);
    float opacity = clamp(m[3], 0.0f, 1.0f);
    float tex_alpha = 1.0f;
    int albedo_tex = -1;
    int rough_tex = -1;
    bb_unpack_mat_tex_indices(m[11], albedo_tex, rough_tex);
    if (u.tex_count > 0u && albedo_tex >= 0) {
        float4 tc = bb_sample_tex_bilinear_rgba(tex_data, u.tex_data_bytes, tex_meta, u.tex_count, albedo_tex, hit.uv, false);
        base *= tc.xyz;
        tex_alpha = tc.w;
    }
    float eff_alpha = clamp(opacity * tex_alpha, 0.0f, 1.0f);
    if (alpha_mode == 1) {
        if (eff_alpha >= alpha_cutoff) {
            trans = float3(0.0f);
            return false;
        }
        return true;
    }
    bool is_tr = (transmission > 0.01f);
    float eff_opacity = is_tr ? ((1.0f - transmission) * eff_alpha) : eff_alpha;
    float pass = clamp(1.0f - eff_opacity, 0.0f, 1.0f);
    if (pass <= 0.005f) {
        trans = float3(0.0f);
        return false;
    }
    float t_amt = is_tr ? (1.0f - transmission) : eff_alpha;
    float3 tint = mix(float3(1.0f), base, t_amt);
    trans *= tint * pass;
    if (max(trans.x, max(trans.y, trans.z)) < 0.01f) {
        trans = float3(0.0f);
        return false;
    }
    return true;
}

static inline float3 bb_trace_shadow_transmittance_sw(
    device const float *nodes,
    device const float *tris,
    device const int *tri_mats,
    device const float *mats,
    device const float *params,
    device const uchar *tex_data,
    device const uint *tex_meta,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    float tmax
) {
    if (u.node_count == 0u || u.tri_count == 0u) return float3(1.0f);
    float3 trans = float3(1.0f);
    float3 cur_o = ro;
    float rem_t = tmax;
    const float eps = 1.0e-3f;
    for (uint skip = 0u; skip < 16u && rem_t > 1.0e-4f; ++skip) {
        bb_hit hit;
        if (!bb_trace_closest(nodes, tris, params, u, cur_o, rd, rem_t, hit, false) || hit.tri_idx < 0) {
            return trans;
        }
        if (!bb_shadow_step_transmittance(hit, tri_mats, mats, tex_data, tex_meta, u, trans)) {
            return float3(0.0f);
        }
        float adv = hit.t + eps;
        cur_o += rd * adv;
        rem_t -= adv;
    }
    return trans;
}

#ifdef BB_ENABLE_HWRT
static inline float3 bb_trace_shadow_transmittance_hw(
    instance_acceleration_structure tlas,
    device const float *tris,
    device const int *tri_mats,
    device const float *mats,
    device const float *params,
    device const uchar *tex_data,
    device const uint *tex_meta,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    float tmax
) {
    if (u.tri_count == 0u || tmax <= 1.0e-4f) return float3(1.0f);
    float3 trans = float3(1.0f);
    float3 cur_o = ro;
    float rem_t = tmax;
    const float eps = 1.0e-3f;
    for (uint skip = 0u; skip < 16u && rem_t > 1.0e-4f; ++skip) {
        ray r;
        r.origin = cur_o;
        r.direction = rd;
        r.min_distance = 1.0e-4f;
        r.max_distance = rem_t;
        intersector<triangle_data, instancing> inter;
        inter.assume_geometry_type(geometry_type::triangle);
        inter.force_opacity(forced_opacity::opaque);
        auto res = inter.intersect(r, tlas, 0xFFu);
        if (res.type != intersection_type::triangle) {
            return trans;
        }
        bb_hit hit;
        hit.t = res.distance;
        hit.u = res.triangle_barycentric_coord.x;
        hit.v = res.triangle_barycentric_coord.y;
        hit.tri_idx = int(res.primitive_id);
        hit.is_floor = 0;
        device const float *tri = tris + uint(hit.tri_idx) * BB_PT_TRI_FLOATS;
        float w = 1.0f - hit.u - hit.v;
        hit.uv = float2(
            tri[18] * w + tri[20] * hit.u + tri[22] * hit.v,
            tri[19] * w + tri[21] * hit.u + tri[23] * hit.v
        );
        if (!bb_shadow_step_transmittance(hit, tri_mats, mats, tex_data, tex_meta, u, trans)) {
            return float3(0.0f);
        }
        float adv = hit.t + eps;
        cur_o += rd * adv;
        rem_t -= adv;
    }
    return trans;
}
#endif

static inline bool bb_sample_nee_light(
    device const float *l,
    float3 hit_pos,
    float3 n,
    thread uint &rng,
    thread float3 &out_wi,
    thread float &out_dist,
    thread float &out_geom,
    thread float &out_intensity,
    thread float3 &out_lcol
) {
    float3 lpos = float3(l[0], l[1], l[2]);
    float hw = l[3];
    float3 ldir = float3(l[4], l[5], l[6]);
    float hh = l[7];
    float3 lu = float3(l[8], l[9], l[10]);
    out_intensity = l[11];
    float3 lv = float3(l[12], l[13], l[14]);
    out_lcol = float3(l[15], l[16], l[17]);

    bool is_area = (hw > 1.0e-5f && hh > 1.0e-5f);
    float3 sp = lpos;
    if (is_area) {
        float su = (bb_rng_f32(rng) * 2.0f - 1.0f) * hw;
        float sv = (bb_rng_f32(rng) * 2.0f - 1.0f) * hh;
        sp = lpos + lu * su + lv * sv;
    }

    float3 to_l = sp - hit_pos;
    float dist2 = dot(to_l, to_l);
    if (dist2 < 1.0e-5f) return false;
    out_dist = sqrt(dist2);
    out_wi = to_l / out_dist;
    float ndotl = dot(n, out_wi);
    if (ndotl <= 0.0f) return false;

    float spot_outer = l[18];
    float spot_inner = l[19];
    float spot_atten = 1.0f;
    if (spot_outer > 0.0f || spot_inner > 0.0f) {
        float cos_theta = -dot(ldir, out_wi);
        if (cos_theta <= spot_outer) return false;
        float span = max(spot_inner - spot_outer, 1.0e-4f);
        float st = clamp((cos_theta - spot_outer) / span, 0.0f, 1.0f);
        spot_atten = st * st * (3.0f - 2.0f * st);
    }

    if (is_area) {
        float lcos = max(0.0f, -dot(ldir, out_wi));
        if (lcos <= 0.0f) return false;
        float area = max(4.0f * hw * hh, 0.01f);
        out_geom = (ndotl * lcos * area * spot_atten) / dist2;
    } else {
        out_geom = (ndotl * spot_atten) / dist2;
    }
    return true;
}

static inline float3 bb_eval_fallback_key(
    float3 n,
    float3 v,
    float3 kdir,
    float3 base,
    float metallic,
    float roughness,
    float3 f0,
    float coat_weight,
    float coat_roughness
) {
    float ndotl = dot(n, kdir);
    float3 diff = base * ((1.0f - metallic) / BB_PI);
    float a = roughness * roughness;
    float a2 = a * a;
    float3 h = bb_norm(v + kdir);
    float ndoth = clamp(dot(n, h), 0.0f, 1.0f);
    float dd = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    float D = a2 / (BB_PI * dd * dd + 1.0e-7f);
    float3 spec = f0 * (D * 0.25f);
    if (coat_weight > 0.001f) {
        float ca = coat_roughness * coat_roughness;
        float ca2 = ca * ca;
        float cdd = ndoth * ndoth * (ca2 - 1.0f) + 1.0f;
        float cD = ca2 / (BB_PI * cdd * cdd + 1.0e-7f);
        spec += float3(coat_weight * 0.04f * cD * 0.25f);
    }
    float3 kcol = float3(2.8f, 2.66f, 2.48f);
    return kcol * ((diff + spec) * ndotl);
}

static inline bool bb_sample_next_bounce(
    float3 rd,
    float3 n,
    float3 v,
    float3 base,
    float metallic,
    float roughness,
    float3 f0,
    uint bounce,
    thread uint &rng,
    thread float3 &throughput,
    thread float3 &next_rd
) {
    float ndotv = clamp(dot(n, v), 0.001f, 1.0f);
    float fres_v = pow(max(1.0f - ndotv, 0.0f), 5.0f);
    float avg_f = (f0.x + f0.y + f0.z) * (1.0f / 3.0f);
    float spec_prob = clamp(avg_f + (1.0f - avg_f) * fres_v, 0.10f, 0.90f);
    if (metallic > 0.5f) spec_prob = clamp(spec_prob + 0.25f * metallic, 0.15f, 0.95f);

    float pick = bb_rng_f32(rng);
    if (pick < spec_prob) {
        float alpha = max(roughness * roughness, 0.002f);
        float3 h = bb_sample_ggx_half(n, alpha, bb_rng_f32(rng), bb_rng_f32(rng));
        next_rd = rd - h * (2.0f * dot(rd, h));
        if (dot(next_rd, n) <= 0.0f) return false;
        float fr = pow(max(1.0f - clamp(dot(v, h), 0.0f, 1.0f), 0.0f), 5.0f);
        float3 F = f0 + (1.0f - f0) * fr;
        throughput *= F * (1.0f / spec_prob);
    } else {
        next_rd = bb_sample_cos_hemi(n, bb_rng_f32(rng), bb_rng_f32(rng));
        throughput *= base * ((1.0f - metallic) / (1.0f - spec_prob));
    }

    if (bounce >= 2u) {
        float p = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05f, 0.95f);
        if (bb_rng_f32(rng) > p) return false;
        throughput *= (1.0f / p);
    }
    return true;
}

static inline float3 bb_trace_ray_sw(
    device const float *nodes,
    device const float *tris,
    device const int *tri_mats,
    device const float *mats,
    device const float *lights,
    device const float *env_rgb,
    device const float *params,
    device const uchar *tex_data,
    device const uint *tex_meta,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    thread uint &rng,
    thread float &out_alpha,
    thread bb_primary_aov &out_aov
) {
    float3 radiance = float3(0.0f);
    float3 throughput = float3(1.0f);
    float exposure = params[7];
    if (exposure <= 0.0f) exposure = 1.0f;
    uint max_bounces = u.bounces == 0u ? 1u : min(u.bounces, 8u);
    bool transparent = (u.flags & BB_PT_FLAG_TRANSPARENT) != 0u;
    out_alpha = 1.0f;
    out_aov.albedo = float3(0.0f);
    out_aov.normal = float3(0.0f);
    out_aov.world_pos = float3(0.0f);
    out_aov.depth = 1.0e20f;
    out_aov.valid = 0.0f;

    uint bounce = 0u;
    uint alpha_skips = 0u;
    float glass_alpha_acc = 0.0f;
    while (bounce < max_bounces) {
        bb_hit hit;
        bool did_hit = bb_trace_closest(nodes, tris, params, u, ro, rd, 1.0e20f, hit);

        if (bounce == 0u && alpha_skips == 0u) {
            float vol_density = params[30];
            if (vol_density > 1.0e-5f && u.light_count > 0u) {
                float t_march_end = did_hit ? min(hit.t, 40.0f) : 40.0f;
                const uint VOL_STEPS = 8u;
                float dt = t_march_end / float(VOL_STEPS);
                float g = 0.55f;
                float g2 = g * g;
                float jitter = bb_rng_f32(rng);
                for (uint vs = 0u; vs < VOL_STEPS; ++vs) {
                    float t_s = (float(vs) + jitter) * dt;
                    float3 vp = ro + rd * t_s;
                    float trans = exp(-vol_density * t_s);
                    for (uint li = 0u; li < u.light_count; ++li) {
                        device const float *l = lights + li * BB_PT_LIGHT_FLOATS;
                        float spot_outer = l[18];
                        float spot_inner = l[19];
                        if (spot_outer <= 0.0f && spot_inner <= 0.0f) continue;
                        float3 lpos = float3(l[0], l[1], l[2]);
                        float3 ldir = float3(l[4], l[5], l[6]);
                        float intensity = l[11];
                        float3 lcol = float3(l[15], l[16], l[17]);
                        float3 to_l = lpos - vp;
                        float d2 = dot(to_l, to_l);
                        if (d2 < 1.0e-4f) continue;
                        float dist = sqrt(d2);
                        float3 wi = to_l / dist;
                        float cos_theta = -dot(ldir, wi);
                        if (cos_theta <= spot_outer) continue;
                        float span = max(spot_inner - spot_outer, 1.0e-4f);
                        float st = clamp((cos_theta - spot_outer) / span, 0.0f, 1.0f);
                        float cone = st * st * (3.0f - 2.0f * st);
                        float3 vsh = bb_trace_shadow_transmittance_sw(nodes, tris, tri_mats, mats, params, tex_data, tex_meta, u, vp, wi, dist - 0.004f);
                        if (vsh.x > 0.005f || vsh.y > 0.005f || vsh.z > 0.005f) {
                            float cos_ph = dot(rd, -wi);
                            float denom = max(1.0f + g2 - 2.0f * g * cos_ph, 1.0e-3f);
                            float phase = (1.0f - g2) / (4.0f * BB_PI * denom * sqrt(denom));
                            radiance += (lcol * vsh) * (intensity * cone * phase * vol_density * trans * dt / max(d2, 0.25f));
                        }
                    }
                }
                throughput *= exp(-vol_density * t_march_end);
            }
        }

        if (!did_hit) {
            if (bounce == 0u && transparent) {
                if (glass_alpha_acc > 0.005f) {
                    out_alpha = clamp(glass_alpha_acc, 0.0f, 1.0f);
                    radiance += throughput * bb_eval_env(env_rgb, params, u.env_w, u.env_h, rd);
                    return radiance * exposure;
                }
                if (dot(radiance, radiance) <= 1.0e-8f) {
                    out_alpha = 0.0f;
                    return float3(0.0f);
                }
                return radiance * exposure;
            }
            radiance += throughput * bb_eval_env(env_rgb, params, u.env_w, u.env_h, rd);
            break;
        }

        float3 base, emissive;
        float opacity, tex_alpha, metallic, roughness, coat_weight, coat_roughness;
        int alpha_mode;
        float alpha_cutoff, transmission, ior;
        bb_eval_hit_material(hit, tri_mats, mats, params, tex_data, tex_meta, u,
                             base, opacity, tex_alpha, metallic, roughness, coat_weight, coat_roughness, emissive,
                             alpha_mode, alpha_cutoff, transmission, ior);

        float eff_alpha = clamp(opacity * tex_alpha, 0.0f, 1.0f);
        if (hit.is_floor == 0 && alpha_mode == 1 && eff_alpha < alpha_cutoff && alpha_skips < 16u) {
            ro = hit.pos + rd * 0.002f;
            alpha_skips++;
            continue;
        }
        bool is_transmissive = (hit.is_floor == 0 && transmission > 0.01f);
        bool is_blend_partial = (hit.is_floor == 0 && alpha_mode == 2 && eff_alpha < 0.99f);
        if ((is_transmissive || is_blend_partial) && alpha_skips < 16u) {
            if (!is_transmissive && eff_alpha < 0.02f) {
                ro = hit.pos + rd * 0.002f;
                alpha_skips++;
                continue;
            }
            bool is_glass = is_transmissive || (roughness < 0.45f && metallic < 0.25f);
            if (!is_glass) {
                if (bb_rng_f32(rng) > eff_alpha) {
                    ro = hit.pos + rd * 0.002f;
                    alpha_skips++;
                    continue;
                }
            } else {
                radiance += throughput * emissive;
                float f0_s = (ior - 1.0f) / (ior + 1.0f);
                float f0_d = f0_s * f0_s;
                float cos_t = clamp(fabs(dot(hit.nrm, rd)), 0.0f, 1.0f);
                float fres = f0_d + (1.0f - f0_d) * pow(max(1.0f - cos_t, 0.0f), 5.0f);
                if (!is_transmissive && eff_alpha < 0.06f) {
                    fres *= clamp((eff_alpha - 0.02f) / 0.04f, 0.0f, 1.0f);
                }
                float trans_clear = is_transmissive ? transmission : clamp(1.0f - eff_alpha, 0.0f, 1.0f);
                if (bounce == 0u) {
                    glass_alpha_acc = max(glass_alpha_acc, max(fres, 1.0f - trans_clear));
                }
                if (bb_rng_f32(rng) < fres) {
                    float r_eff = clamp(roughness, 0.02f, 0.65f);
                    float3 h = bb_sample_ggx_half(hit.nrm, r_eff * r_eff, bb_rng_f32(rng), bb_rng_f32(rng));
                    float3 refl = rd - h * (2.0f * dot(rd, h));
                    if (dot(refl, hit.nrm) <= 0.0f) {
                        refl = rd - hit.nrm * (2.0f * dot(rd, hit.nrm));
                    }
                    ro = hit.pos + hit.nrm * 0.002f;
                    rd = bb_norm(refl);
                    bounce++;
                    continue;
                } else {
                    float3 tint = mix(float3(1.0f), base, 1.0f - trans_clear);
                    throughput *= tint;
                    ro = hit.pos + rd * 0.002f;
                    alpha_skips++;
                    continue;
                }
            }
        }

        if (bounce == 0u) {
            out_aov.albedo = base;
            out_aov.normal = hit.nrm;
            out_aov.world_pos = hit.pos;
            out_aov.depth = hit.t;
            out_aov.valid = 1.0f;
        }

        radiance += throughput * emissive;
        float3 n = hit.nrm;
        float3 v = -rd;
        float3 f0 = mix(float3(0.04f), base, metallic);

        if (u.light_count > 0u) {
            uint n_pick = u.light_count;
            uint lbase = 0u;
            uint lstride = 1u;
            float light_weight = 1.0f;
            if (u.light_count > 2u) {
                n_pick = (bounce == 0u) ? 2u : 1u;
                lbase = min(uint(bb_rng_f32(rng) * float(u.light_count)), u.light_count - 1u);
                lstride = u.light_count / n_pick;
                light_weight = float(u.light_count) / float(n_pick);
            }
            for (uint ki = 0u; ki < n_pick; ++ki) {
                uint li = lbase + ki * lstride;
                if (li >= u.light_count) li -= u.light_count;
                float3 wi, lcol;
                float dist, geom, intensity;
                if (!bb_sample_nee_light(lights + li * BB_PT_LIGHT_FLOATS, hit.pos, n, rng, wi, dist, geom, intensity, lcol)) {
                    continue;
                }
                float3 sh_trans = bb_trace_shadow_transmittance_sw(nodes, tris, tri_mats, mats, params, tex_data, tex_meta, u, hit.pos + n * 0.002f, wi, dist - 0.004f);
                if (sh_trans.x > 0.005f || sh_trans.y > 0.005f || sh_trans.z > 0.005f) {
                    float3 brdf = bb_eval_brdf_ggx(n, v, wi, base, metallic, roughness, f0, coat_weight, coat_roughness);
                    radiance += throughput * (lcol * sh_trans * (intensity * geom * light_weight)) * brdf;
                }
            }
        } else {
            float3 kdir = bb_norm(float3(
                0.55f + (bb_rng_f32(rng) - 0.5f) * 0.16f,
                0.78f + (bb_rng_f32(rng) - 0.5f) * 0.16f,
                0.42f + (bb_rng_f32(rng) - 0.5f) * 0.16f
            ));
            if (dot(n, kdir) > 0.0f) {
                float3 sh_trans = bb_trace_shadow_transmittance_sw(nodes, tris, tri_mats, mats, params, tex_data, tex_meta, u, hit.pos + n * 0.002f, kdir, 1.0e20f);
                if (sh_trans.x > 0.005f || sh_trans.y > 0.005f || sh_trans.z > 0.005f) {
                    radiance += throughput * sh_trans * bb_eval_fallback_key(n, v, kdir, base, metallic, roughness, f0, coat_weight, coat_roughness);
                }
            }
        }

        float3 next_rd;
        if (!bb_sample_next_bounce(rd, n, v, base, metallic, roughness, f0, bounce, rng, throughput, next_rd)) break;
        ro = hit.pos + n * 0.002f;
        rd = bb_norm(next_rd);
        bounce++;
    }

    return radiance * exposure;
}

#ifdef BB_ENABLE_HWRT
static inline float3 bb_trace_ray_hw(
    instance_acceleration_structure tlas,
    device const float *tris,
    device const int *tri_mats,
    device const float *mats,
    device const float *lights,
    device const float *env_rgb,
    device const float *params,
    device const uchar *tex_data,
    device const uint *tex_meta,
    constant bb_pt_uniforms &u,
    float3 ro,
    float3 rd,
    thread uint &rng,
    thread float &out_alpha,
    thread bb_primary_aov &out_aov
) {
    float3 radiance = float3(0.0f);
    float3 throughput = float3(1.0f);
    float exposure = params[7];
    if (exposure <= 0.0f) exposure = 1.0f;
    uint max_bounces = u.bounces == 0u ? 1u : min(u.bounces, 8u);
    bool transparent = (u.flags & BB_PT_FLAG_TRANSPARENT) != 0u;
    out_alpha = 1.0f;
    out_aov.albedo = float3(0.0f);
    out_aov.normal = float3(0.0f);
    out_aov.world_pos = float3(0.0f);
    out_aov.depth = 1.0e20f;
    out_aov.valid = 0.0f;

    uint bounce = 0u;
    uint alpha_skips = 0u;
    float glass_alpha_acc = 0.0f;
    while (bounce < max_bounces) {
        bb_hit hit;
        bool did_hit = bb_trace_closest_hw(tlas, tris, params, u, ro, rd, 1.0e20f, hit);

        if (bounce == 0u && alpha_skips == 0u) {
            float vol_density = params[30];
            if (vol_density > 1.0e-5f && u.light_count > 0u) {
                float t_march_end = did_hit ? min(hit.t, 40.0f) : 40.0f;
                const uint VOL_STEPS = 8u;
                float dt = t_march_end / float(VOL_STEPS);
                float g = 0.55f;
                float g2 = g * g;
                float jitter = bb_rng_f32(rng);
                for (uint vs = 0u; vs < VOL_STEPS; ++vs) {
                    float t_s = (float(vs) + jitter) * dt;
                    float3 vp = ro + rd * t_s;
                    float trans = exp(-vol_density * t_s);
                    for (uint li = 0u; li < u.light_count; ++li) {
                        device const float *l = lights + li * BB_PT_LIGHT_FLOATS;
                        float spot_outer = l[18];
                        float spot_inner = l[19];
                        if (spot_outer <= 0.0f && spot_inner <= 0.0f) continue;
                        float3 lpos = float3(l[0], l[1], l[2]);
                        float3 ldir = float3(l[4], l[5], l[6]);
                        float intensity = l[11];
                        float3 lcol = float3(l[15], l[16], l[17]);
                        float3 to_l = lpos - vp;
                        float d2 = dot(to_l, to_l);
                        if (d2 < 1.0e-4f) continue;
                        float dist = sqrt(d2);
                        float3 wi = to_l / dist;
                        float cos_theta = -dot(ldir, wi);
                        if (cos_theta <= spot_outer) continue;
                        float span = max(spot_inner - spot_outer, 1.0e-4f);
                        float st = clamp((cos_theta - spot_outer) / span, 0.0f, 1.0f);
                        float cone = st * st * (3.0f - 2.0f * st);
                        float3 vsh = bb_trace_shadow_transmittance_hw(tlas, tris, tri_mats, mats, params, tex_data, tex_meta, u, vp, wi, dist - 0.004f);
                        if (vsh.x > 0.005f || vsh.y > 0.005f || vsh.z > 0.005f) {
                            float cos_ph = dot(rd, -wi);
                            float denom = max(1.0f + g2 - 2.0f * g * cos_ph, 1.0e-3f);
                            float phase = (1.0f - g2) / (4.0f * BB_PI * denom * sqrt(denom));
                            radiance += (lcol * vsh) * (intensity * cone * phase * vol_density * trans * dt / max(d2, 0.25f));
                        }
                    }
                }
                throughput *= exp(-vol_density * t_march_end);
            }
        }

        if (!did_hit) {
            if (bounce == 0u && transparent) {
                if (glass_alpha_acc > 0.005f) {
                    out_alpha = clamp(glass_alpha_acc, 0.0f, 1.0f);
                    radiance += throughput * bb_eval_env(env_rgb, params, u.env_w, u.env_h, rd);
                    return radiance * exposure;
                }
                if (dot(radiance, radiance) <= 1.0e-8f) {
                    out_alpha = 0.0f;
                    return float3(0.0f);
                }
                return radiance * exposure;
            }
            radiance += throughput * bb_eval_env(env_rgb, params, u.env_w, u.env_h, rd);
            break;
        }

        float3 base, emissive;
        float opacity, tex_alpha, metallic, roughness, coat_weight, coat_roughness;
        int alpha_mode;
        float alpha_cutoff, transmission, ior;
        bb_eval_hit_material(hit, tri_mats, mats, params, tex_data, tex_meta, u,
                             base, opacity, tex_alpha, metallic, roughness, coat_weight, coat_roughness, emissive,
                             alpha_mode, alpha_cutoff, transmission, ior);

        float eff_alpha = clamp(opacity * tex_alpha, 0.0f, 1.0f);
        if (hit.is_floor == 0 && alpha_mode == 1 && eff_alpha < alpha_cutoff && alpha_skips < 16u) {
            ro = hit.pos + rd * 0.002f;
            alpha_skips++;
            continue;
        }
        bool is_transmissive = (hit.is_floor == 0 && transmission > 0.01f);
        bool is_blend_partial = (hit.is_floor == 0 && alpha_mode == 2 && eff_alpha < 0.99f);
        if ((is_transmissive || is_blend_partial) && alpha_skips < 16u) {
            if (!is_transmissive && eff_alpha < 0.02f) {
                ro = hit.pos + rd * 0.002f;
                alpha_skips++;
                continue;
            }
            bool is_glass = is_transmissive || (roughness < 0.45f && metallic < 0.25f);
            if (!is_glass) {
                if (bb_rng_f32(rng) > eff_alpha) {
                    ro = hit.pos + rd * 0.002f;
                    alpha_skips++;
                    continue;
                }
            } else {
                radiance += throughput * emissive;
                float f0_s = (ior - 1.0f) / (ior + 1.0f);
                float f0_d = f0_s * f0_s;
                float cos_t = clamp(fabs(dot(hit.nrm, rd)), 0.0f, 1.0f);
                float fres = f0_d + (1.0f - f0_d) * pow(max(1.0f - cos_t, 0.0f), 5.0f);
                if (!is_transmissive && eff_alpha < 0.06f) {
                    fres *= clamp((eff_alpha - 0.02f) / 0.04f, 0.0f, 1.0f);
                }
                float trans_clear = is_transmissive ? transmission : clamp(1.0f - eff_alpha, 0.0f, 1.0f);
                if (bounce == 0u) {
                    glass_alpha_acc = max(glass_alpha_acc, max(fres, 1.0f - trans_clear));
                }
                if (bb_rng_f32(rng) < fres) {
                    float r_eff = clamp(roughness, 0.02f, 0.65f);
                    float3 h = bb_sample_ggx_half(hit.nrm, r_eff * r_eff, bb_rng_f32(rng), bb_rng_f32(rng));
                    float3 refl = rd - h * (2.0f * dot(rd, h));
                    if (dot(refl, hit.nrm) <= 0.0f) {
                        refl = rd - hit.nrm * (2.0f * dot(rd, hit.nrm));
                    }
                    ro = hit.pos + hit.nrm * 0.002f;
                    rd = bb_norm(refl);
                    bounce++;
                    continue;
                } else {
                    float3 tint = mix(float3(1.0f), base, 1.0f - trans_clear);
                    throughput *= tint;
                    ro = hit.pos + rd * 0.002f;
                    alpha_skips++;
                    continue;
                }
            }
        }

        if (bounce == 0u) {
            out_aov.albedo = base;
            out_aov.normal = hit.nrm;
            out_aov.world_pos = hit.pos;
            out_aov.depth = hit.t;
            out_aov.valid = 1.0f;
        }

        radiance += throughput * emissive;
        float3 n = hit.nrm;
        float3 v = -rd;
        float3 f0 = mix(float3(0.04f), base, metallic);

        if (u.light_count > 0u) {
            uint n_pick = u.light_count;
            uint lbase = 0u;
            uint lstride = 1u;
            float light_weight = 1.0f;
            if (u.light_count > 2u) {
                n_pick = (bounce == 0u) ? 2u : 1u;
                lbase = min(uint(bb_rng_f32(rng) * float(u.light_count)), u.light_count - 1u);
                lstride = u.light_count / n_pick;
                light_weight = float(u.light_count) / float(n_pick);
            }
            for (uint ki = 0u; ki < n_pick; ++ki) {
                uint li = lbase + ki * lstride;
                if (li >= u.light_count) li -= u.light_count;
                float3 wi, lcol;
                float dist, geom, intensity;
                if (!bb_sample_nee_light(lights + li * BB_PT_LIGHT_FLOATS, hit.pos, n, rng, wi, dist, geom, intensity, lcol)) {
                    continue;
                }
                float3 sh_trans = bb_trace_shadow_transmittance_hw(tlas, tris, tri_mats, mats, params, tex_data, tex_meta, u, hit.pos + n * 0.002f, wi, dist - 0.004f);
                if (sh_trans.x > 0.005f || sh_trans.y > 0.005f || sh_trans.z > 0.005f) {
                    float3 brdf = bb_eval_brdf_ggx(n, v, wi, base, metallic, roughness, f0, coat_weight, coat_roughness);
                    radiance += throughput * (lcol * sh_trans * (intensity * geom * light_weight)) * brdf;
                }
            }
        } else {
            float3 kdir = bb_norm(float3(
                0.55f + (bb_rng_f32(rng) - 0.5f) * 0.16f,
                0.78f + (bb_rng_f32(rng) - 0.5f) * 0.16f,
                0.42f + (bb_rng_f32(rng) - 0.5f) * 0.16f
            ));
            if (dot(n, kdir) > 0.0f) {
                float3 sh_trans = bb_trace_shadow_transmittance_hw(tlas, tris, tri_mats, mats, params, tex_data, tex_meta, u, hit.pos + n * 0.002f, kdir, 1.0e20f);
                if (sh_trans.x > 0.005f || sh_trans.y > 0.005f || sh_trans.z > 0.005f) {
                    radiance += throughput * sh_trans * bb_eval_fallback_key(n, v, kdir, base, metallic, roughness, f0, coat_weight, coat_roughness);
                }
            }
        }

        float3 next_rd;
        if (!bb_sample_next_bounce(rd, n, v, base, metallic, roughness, f0, bounce, rng, throughput, next_rd)) break;
        ro = hit.pos + n * 0.002f;
        rd = bb_norm(next_rd);
        bounce++;
    }

    return radiance * exposure;
}
#endif

static inline void bb_setup_cam_basis(
    device const float *params,
    uint width,
    uint height,
    thread float3 &eye,
    thread float3 &fwd,
    thread float3 &right,
    thread float3 &cup,
    thread float &tan_half_fov,
    thread float &aspect,
    thread float &aperture,
    thread float &focus_dist
) {
    eye = float3(params[0], params[1], params[2]);
    float fov_deg = params[3] > 1.0f ? params[3] : 38.0f;
    float3 target = float3(params[4], params[5], params[6]);
    float3 up = float3(params[8], params[9], params[10]);
    if (dot(up, up) < 1.0e-6f) up = float3(0.0f, 1.0f, 0.0f);

    fwd = bb_norm(target - eye);
    right = bb_norm(cross(fwd, up));
    cup = cross(right, fwd);
    float roll = params[29];
    if (fabs(roll) > 1.0e-6f) {
        float cr = cos(roll);
        float sr = sin(roll);
        float3 r0 = right;
        float3 u0 = cup;
        right = r0 * cr + u0 * sr;
        cup   = u0 * cr - r0 * sr;
    }
    tan_half_fov = tan(fov_deg * BB_PI / 360.0f);
    aspect = float(width) / float(height);
    aperture = max(params[27], 0.0f);
    focus_dist = params[28];
    if (focus_dist <= 0.0f) {
        float3 delta = target - eye;
        focus_dist = sqrt(dot(delta, delta));
        if (focus_dist < 1.0e-4f) focus_dist = 1.0f;
    }
}

static inline void bb_write_pixel_aov(
    constant bb_pt_uniforms &u,
    uint pi,
    float3 alb_acc,
    float3 nrm_acc,
    float3 pos_acc,
    float depth_acc,
    float hit_count,
    device float4 *out_aov_albedo,
    device float4 *out_aov_normal,
    device float4 *out_aov_world_pos
) {
    if ((u.flags & BB_PT_FLAG_SVGF) == 0u) return;
    if (hit_count > 0.0f) {
        float inv_h = 1.0f / hit_count;
        out_aov_albedo[pi] = float4(alb_acc * inv_h, 1.0f);
        float3 nn = nrm_acc * inv_h;
        float nl2 = dot(nn, nn);
        nn = (nl2 > 1.0e-8f) ? (nn * rsqrt(nl2)) : float3(0.0f, 1.0f, 0.0f);
        out_aov_normal[pi] = float4(nn, depth_acc * inv_h);
        out_aov_world_pos[pi] = float4(pos_acc * inv_h, 1.0f);
    } else {
        out_aov_albedo[pi] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_aov_normal[pi] = float4(0.0f, 0.0f, 0.0f, 1.0e20f);
        out_aov_world_pos[pi] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

kernel void bb_pt_bvh_kernel(
    device const float *nodes            [[buffer(0)]],
    device const float *tris             [[buffer(1)]],
    device const int   *tri_mats         [[buffer(2)]],
    device const float *mats             [[buffer(3)]],
    device const float *lights           [[buffer(4)]],
    device const float *env_rgb          [[buffer(5)]],
    device const float *params           [[buffer(6)]],
    device const uchar *tex_data         [[buffer(7)]],
    device const uint  *tex_meta         [[buffer(8)]],
    constant bb_pt_uniforms &u           [[buffer(9)]],
    device float4      *out_hdr          [[buffer(10)]],
    device float4      *out_aov_albedo   [[buffer(11)]],
    device float4      *out_aov_normal   [[buffer(12)]],
    device float4      *out_aov_world_pos [[buffer(13)]],
    uint2 gid                            [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    float3 eye, fwd, right, cup;
    float tan_half_fov, aspect, aperture, focus_dist;
    bb_setup_cam_basis(params, u.width, u.height, eye, fwd, right, cup, tan_half_fov, aspect, aperture, focus_dist);

    uint spp = u.samples == 0u ? 1u : u.samples;
    float inv_spp = 1.0f / float(spp);

    uint rng = bb_hash_u32(gid.x * 1973u ^ gid.y * 9277u ^ u.seed * 26699u ^ 0x9e3779b9u);
    float3 acc = float3(0.0f);
    float alpha_acc = 0.0f;
    float3 alb_acc = float3(0.0f);
    float3 nrm_acc = float3(0.0f);
    float3 pos_acc = float3(0.0f);
    float depth_acc = 0.0f;
    float hit_count = 0.0f;

    for (uint s = 0u; s < spp; ++s) {
        float jx = bb_rng_f32(rng);
        float jy = bb_rng_f32(rng);
        float ndc_x = ((float(gid.x) + jx) / float(u.width)) * 2.0f - 1.0f;
        float ndc_y = 1.0f - ((float(gid.y) + jy) / float(u.height)) * 2.0f;
        float3 ray_o = eye;
        float3 rd = bb_norm(fwd + right * (ndc_x * aspect * tan_half_fov) + cup * (ndc_y * tan_half_fov));
        if (aperture > 1.0e-6f) {
            float r1 = bb_rng_f32(rng);
            float r2 = bb_rng_f32(rng);
            float lr = sqrt(r1) * aperture;
            float lphi = BB_TAU * r2;
            float3 lens_off = right * (cos(lphi) * lr) + cup * (sin(lphi) * lr);
            float t_focus = focus_dist / max(dot(rd, fwd), 1.0e-4f);
            float3 focus_pt = eye + rd * t_focus;
            ray_o = eye + lens_off;
            rd = bb_norm(focus_pt - ray_o);
        }
        float a = 1.0f;
        bb_primary_aov aov;
        float3 col = bb_trace_ray_sw(
            nodes, tris, tri_mats, mats, lights, env_rgb, params, tex_data, tex_meta, u,
            ray_o, rd, rng, a, aov
        );
        col = min(col, float3(16.0f));
        acc += col;
        alpha_acc += a;
        if (aov.valid > 0.5f) {
            alb_acc += aov.albedo;
            nrm_acc += aov.normal;
            pos_acc += aov.world_pos;
            depth_acc += aov.depth;
            hit_count += 1.0f;
        }
    }

    uint pi = gid.y * u.width + gid.x;
    out_hdr[pi] = float4(acc * inv_spp, clamp(alpha_acc * inv_spp, 0.0f, 1.0f));
    bb_write_pixel_aov(u, pi, alb_acc, nrm_acc, pos_acc, depth_acc, hit_count,
                       out_aov_albedo, out_aov_normal, out_aov_world_pos);
}

#ifdef BB_ENABLE_HWRT
kernel void bb_pt_bvh_hwrt_kernel(
    device const float *nodes            [[buffer(0)]],
    device const float *tris             [[buffer(1)]],
    device const int   *tri_mats         [[buffer(2)]],
    device const float *mats             [[buffer(3)]],
    device const float *lights           [[buffer(4)]],
    device const float *env_rgb          [[buffer(5)]],
    device const float *params           [[buffer(6)]],
    device const uchar *tex_data         [[buffer(7)]],
    device const uint  *tex_meta         [[buffer(8)]],
    constant bb_pt_uniforms &u           [[buffer(9)]],
    device float4      *out_hdr          [[buffer(10)]],
    device float4      *out_aov_albedo   [[buffer(11)]],
    device float4      *out_aov_normal   [[buffer(12)]],
    device float4      *out_aov_world_pos [[buffer(13)]],
    instance_acceleration_structure tlas [[buffer(14)]],
    uint2 gid                            [[thread_position_in_grid]]
) {
    (void)nodes;
    if (gid.x >= u.width || gid.y >= u.height) return;

    float3 eye, fwd, right, cup;
    float tan_half_fov, aspect, aperture, focus_dist;
    bb_setup_cam_basis(params, u.width, u.height, eye, fwd, right, cup, tan_half_fov, aspect, aperture, focus_dist);

    uint spp = u.samples == 0u ? 1u : u.samples;
    float inv_spp = 1.0f / float(spp);

    uint rng = bb_hash_u32(gid.x * 1973u ^ gid.y * 9277u ^ u.seed * 26699u ^ 0x9e3779b9u);
    float3 acc = float3(0.0f);
    float alpha_acc = 0.0f;
    float3 alb_acc = float3(0.0f);
    float3 nrm_acc = float3(0.0f);
    float3 pos_acc = float3(0.0f);
    float depth_acc = 0.0f;
    float hit_count = 0.0f;

    for (uint s = 0u; s < spp; ++s) {
        float jx = bb_rng_f32(rng);
        float jy = bb_rng_f32(rng);
        float ndc_x = ((float(gid.x) + jx) / float(u.width)) * 2.0f - 1.0f;
        float ndc_y = 1.0f - ((float(gid.y) + jy) / float(u.height)) * 2.0f;
        float3 ray_o = eye;
        float3 rd = bb_norm(fwd + right * (ndc_x * aspect * tan_half_fov) + cup * (ndc_y * tan_half_fov));
        if (aperture > 1.0e-6f) {
            float r1 = bb_rng_f32(rng);
            float r2 = bb_rng_f32(rng);
            float lr = sqrt(r1) * aperture;
            float lphi = BB_TAU * r2;
            float3 lens_off = right * (cos(lphi) * lr) + cup * (sin(lphi) * lr);
            float t_focus = focus_dist / max(dot(rd, fwd), 1.0e-4f);
            float3 focus_pt = eye + rd * t_focus;
            ray_o = eye + lens_off;
            rd = bb_norm(focus_pt - ray_o);
        }
        float a = 1.0f;
        bb_primary_aov aov;
        float3 col = bb_trace_ray_hw(
            tlas, tris, tri_mats, mats, lights, env_rgb, params, tex_data, tex_meta, u,
            ray_o, rd, rng, a, aov
        );
        col = min(col, float3(16.0f));
        acc += col;
        alpha_acc += a;
        if (aov.valid > 0.5f) {
            alb_acc += aov.albedo;
            nrm_acc += aov.normal;
            pos_acc += aov.world_pos;
            depth_acc += aov.depth;
            hit_count += 1.0f;
        }
    }

    uint pi = gid.y * u.width + gid.x;
    out_hdr[pi] = float4(acc * inv_spp, clamp(alpha_acc * inv_spp, 0.0f, 1.0f));
    bb_write_pixel_aov(u, pi, alb_acc, nrm_acc, pos_acc, depth_acc, hit_count,
                       out_aov_albedo, out_aov_normal, out_aov_world_pos);
}
#endif

static inline float bb_luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

// SVGF Pass 1: temporal reprojection + disocclusion rejection + clamped variance moments.
kernel void bb_svgf_temporal_kernel(
    device const float4 *in_hdr         [[buffer(0)]],
    device const float4 *in_albedo      [[buffer(1)]],
    device const float4 *in_normal      [[buffer(2)]],
    device const float4 *in_world_pos   [[buffer(3)]],
    device const float4 *prev_hdr       [[buffer(4)]],
    device const float4 *prev_moments   [[buffer(5)]],
    device const float4 *prev_albedo    [[buffer(6)]],
    device const float4 *prev_normal    [[buffer(7)]],
    device float4       *out_accum_hdr  [[buffer(8)]],
    device float4       *out_moments    [[buffer(9)]],
    device float4       *out_col_var    [[buffer(10)]],
    constant bb_svgf_uniforms &u        [[buffer(11)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    uint w = u.width;
    uint h = u.height;
    uint ci = gid.y * w + gid.x;

    float4 cur_h = in_hdr[ci];
    float3 cur_c = cur_h.xyz;
    float cur_a = cur_h.w;
    float cur_lum = bb_luma(cur_c);

    float4 alb = in_albedo[ci];
    float4 nrm_d = in_normal[ci];
    float4 wp = in_world_pos[ci];
    bool cur_valid = (alb.w > 0.5f) && (wp.w > 0.5f);

    if (!cur_valid) {
        out_accum_hdr[ci] = float4(cur_c, cur_a);
        out_moments[ci] = float4(cur_lum, cur_lum * cur_lum, 1.0f, 0.0f);
        out_col_var[ci] = float4(cur_c, 0.0f);
        return;
    }

    float3 h_col = float3(0.0f);
    float h_m1 = 0.0f;
    float h_m2 = 0.0f;
    float h_len = 0.0f;
    float wsum = 0.0f;

    if (u.reset == 0u) {
        float4 p4 = float4(wp.xyz, 1.0f);
        float cz = dot(u.prev_vp_r2, p4);
        if (cz > 1.0e-4f) {
            float ndc_x = dot(u.prev_vp_r0, p4) / cz;
            float ndc_y = dot(u.prev_vp_r1, p4) / cz;
            float uv_x = (ndc_x + 1.0f) * 0.5f;
            float uv_y = (1.0f - ndc_y) * 0.5f;
            if (uv_x >= 0.0f && uv_x <= 1.0f && uv_y >= 0.0f && uv_y <= 1.0f) {
                float px = uv_x * float(w) - 0.5f;
                float py = uv_y * float(h) - 0.5f;
                int ix = int(floor(px));
                int iy = int(floor(py));
                float fx = px - float(ix);
                float fy = py - float(iy);

                float3 rel_prev = wp.xyz - u.prev_eye_fov.xyz;
                float reproj_dist = sqrt(dot(rel_prev, rel_prev));
                float z_tol = max(u.depth_thresh * max(reproj_dist, 0.1f), 0.04f);

                const int ox[4] = { 0, 1, 0, 1 };
                const int oy[4] = { 0, 0, 1, 1 };
                const float bw[4] = {
                    (1.0f - fx) * (1.0f - fy),
                    fx * (1.0f - fy),
                    (1.0f - fx) * fy,
                    fx * fy
                };

                for (int k = 0; k < 4; ++k) {
                    int nx = ix + ox[k];
                    int ny = iy + oy[k];
                    if (nx < 0 || nx >= int(w) || ny < 0 || ny >= int(h)) continue;
                    uint ni = uint(ny) * w + uint(nx);
                    float4 p_alb = prev_albedo[ni];
                    if (p_alb.w < 0.5f) continue;
                    float4 p_nd = prev_normal[ni];
                    if (dot(nrm_d.xyz, p_nd.xyz) < u.normal_thresh) continue;
                    if (fabs(p_nd.w - reproj_dist) > z_tol) continue;
                    float3 da = alb.xyz - p_alb.xyz;
                    if (dot(da, da) > 0.25f) continue;

                    float wt = bw[k];
                    if (wt <= 1.0e-5f) continue;
                    float4 pm = prev_moments[ni];
                    h_col += prev_hdr[ni].xyz * wt;
                    h_m1 += pm.x * wt;
                    h_m2 += pm.y * wt;
                    h_len += pm.z * wt;
                    wsum += wt;
                }
            }
        }
    }

    float3 out_c = cur_c;
    float m1 = cur_lum;
    float m2 = cur_lum * cur_lum;
    float new_len = 1.0f;
    float var = 1.0f;

    if (wsum > 1.0e-4f) {
        float inv_w = 1.0f / wsum;
        h_col *= inv_w;
        h_m1 *= inv_w;
        h_m2 *= inv_w;
        new_len = min(h_len * inv_w + 1.0f, 32.0f);
        float alpha = max(u.alpha_min, 1.0f / new_len);
        out_c = mix(h_col, cur_c, alpha);
        m1 = mix(h_m1, cur_lum, alpha);
        m2 = mix(h_m2, cur_lum * cur_lum, alpha);
        var = clamp(m2 - m1 * m1, 0.0f, 16.0f);
    }

    out_accum_hdr[ci] = float4(out_c, cur_a);
    out_moments[ci] = float4(m1, m2, new_len, var);
    out_col_var[ci] = float4(out_c, var);
}

// SVGF Pass 2 (x3): edge-stopping A-Trous wavelet filter with variance propagation.
kernel void bb_svgf_atrous_kernel(
    device const float4 *in_col_var  [[buffer(0)]],
    device const float4 *in_albedo   [[buffer(1)]],
    device const float4 *in_normal   [[buffer(2)]],
    device float4       *out_col_var [[buffer(3)]],
    constant bb_svgf_uniforms &u     [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    uint w = u.width;
    uint h = u.height;
    uint ci = gid.y * w + gid.x;

    float4 center = in_col_var[ci];
    float4 alb_p = in_albedo[ci];
    if (alb_p.w < 0.5f) {
        out_col_var[ci] = center;
        return;
    }

    float4 nd_p = in_normal[ci];
    float3 n_p = nd_p.xyz;
    float z_p = nd_p.w;
    float lum_p = bb_luma(center.xyz);
    float var_p = max(center.w, 0.0f);

    float sigma_z = 0.08f * float(u.step) * max(z_p, 0.1f) + 1.0e-3f;
    float inv_sigma_z = 1.0f / sigma_z;
    float sigma_l = 4.0f * sqrt(var_p) + 0.05f;
    float inv_sigma_l = 1.0f / sigma_l;

    const float kw[5] = { 1.0f, 4.0f, 6.0f, 4.0f, 1.0f };
    int step = int(u.step);
    int ix = int(gid.x);
    int iy = int(gid.y);

    float3 sum_c = float3(0.0f);
    float sum_v = 0.0f;
    float wsum = 0.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        int ny = clamp(iy + dy * step, 0, int(h) - 1);
        float wy = kw[dy + 2];
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = clamp(ix + dx * step, 0, int(w) - 1);
            uint ni = uint(ny) * w + uint(nx);
            float4 alb_q = in_albedo[ni];
            if (alb_q.w < 0.5f) continue;

            float4 nd_q = in_normal[ni];
            float4 q = in_col_var[ni];

            float wn = pow(max(0.0f, dot(n_p, nd_q.xyz)), 16.0f);
            float wz = exp(-fabs(z_p - nd_q.w) * inv_sigma_z);
            float wl = exp(-fabs(lum_p - bb_luma(q.xyz)) * inv_sigma_l);
            float3 da = alb_p.xyz - alb_q.xyz;
            float wa = exp(-dot(da, da) * 16.0f);

            float wt = wy * kw[dx + 2] * wn * wz * wl * wa;
            sum_c += q.xyz * wt;
            sum_v += (wt * wt) * max(q.w, 0.0f);
            wsum += wt;
        }
    }

    if (wsum > 1.0e-6f) {
        float inv_w = 1.0f / wsum;
        out_col_var[ci] = float4(sum_c * inv_w, clamp(sum_v * (inv_w * inv_w), 0.0f, 16.0f));
    } else {
        out_col_var[ci] = center;
    }
}

// SVGF Pass 3: ACES filmic tonemapping + linear->sRGB to uchar4 RGBA.
kernel void bb_svgf_tonemap_kernel(
    device const float4 *in_col_var [[buffer(0)]],
    device const float4 *in_hdr     [[buffer(1)]],
    device uchar4       *out_rgba   [[buffer(2)]],
    constant bb_svgf_uniforms &u    [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint ci = gid.y * u.width + gid.x;
    float3 mapped = bb_aces(in_col_var[ci].xyz);
    float alpha = in_hdr[ci].w;
    out_rgba[ci] = uchar4(
        bb_lin_to_srgb_u8(mapped.x),
        bb_lin_to_srgb_u8(mapped.y),
        bb_lin_to_srgb_u8(mapped.z),
        uchar(clamp(alpha * 255.0f + 0.5f, 0.0f, 255.0f))
    );
}

// Separate compute pass: edge-preserving 3x3 bilateral filter + ACES filmic tonemapping to uchar4 RGBA.
kernel void bb_pt_denoise_tonemap_kernel(
    device const float4 *in_hdr  [[buffer(0)]],
    device uchar4       *out_rgba [[buffer(1)]],
    constant bb_pt_uniforms &u   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    uint w = u.width;
    uint h = u.height;
    uint ci = gid.y * w + gid.x;
    float4 center = in_hdr[ci];
    float3 col = center.xyz;
    float alpha = center.w;

    if ((u.flags & BB_PT_FLAG_DENOISE) != 0u) {
        float3 sum = col;
        float wsum = 1.0f;
        int ix = int(gid.x);
        int iy = int(gid.y);
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = iy + dy;
            if (ny < 0 || ny >= int(h)) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = ix + dx;
                if (nx < 0 || nx >= int(w)) continue;
                float3 nc = in_hdr[uint(ny) * w + uint(nx)].xyz;
                float3 diff = nc - col;
                float d2 = dot(diff, diff);
                float wt = exp(-d2 * 4.5f) * 0.65f;
                sum += nc * wt;
                wsum += wt;
            }
        }
        col = sum * (1.0f / wsum);
    }

    float3 mapped = bb_aces(col);
    out_rgba[ci] = uchar4(
        bb_lin_to_srgb_u8(mapped.x),
        bb_lin_to_srgb_u8(mapped.y),
        bb_lin_to_srgb_u8(mapped.z),
        uchar(clamp(alpha * 255.0f + 0.5f, 0.0f, 255.0f))
    );
}
