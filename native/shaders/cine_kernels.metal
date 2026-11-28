#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Kernel 1: Zero-copy IOSurface BGRA8 MTLTexture -> Shared FP16 RGB Buffer
// ============================================================================
struct ExtractParams {
    uint width;
    uint height;
    uint batch_offset_elems;
};

kernel void bgra_tex_to_fp16_rgb(
    texture2d<half, access::read> inTex [[texture(0)]],
    device half* outBuf [[buffer(0)]],
    constant ExtractParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    half4 rgba = inTex.read(gid);
    uint idx = p.batch_offset_elems + (gid.y * p.width + gid.x) * 3u;
    outBuf[idx + 0u] = rgba.r;
    outBuf[idx + 1u] = rgba.g;
    outBuf[idx + 2u] = rgba.b;
}

// ============================================================================
// Kernel 2: Pure-Metal GPU Arbitrary-Timestep Optical Flow VFI
// ============================================================================
struct VfiParams {
    uint width;
    uint height;
    float t;
    uint out_offset;
};

inline float luma_at(const device half* buf, int x, int y, int w, int h) {
    int cx = clamp(x, 0, w - 1);
    int cy = clamp(y, 0, h - 1);
    uint idx = uint(cy * w + cx) * 3u;
    return 0.2126f * float(buf[idx]) + 0.7152f * float(buf[idx + 1u]) + 0.0722f * float(buf[idx + 2u]);
}

inline float3 sample_rgb_bilinear(const device half* buf, float fx, float fy, int w, int h) {
    float x = clamp(fx, 0.0f, float(w - 1));
    float y = clamp(fy, 0.0f, float(h - 1));
    int x0 = int(floor(x));
    int y0 = int(floor(y));
    int x1 = min(x0 + 1, w - 1);
    int y1 = min(y0 + 1, h - 1);
    float wx = x - float(x0);
    float wy = y - float(y0);

    uint i00 = uint(y0 * w + x0) * 3u;
    uint i10 = uint(y0 * w + x1) * 3u;
    uint i01 = uint(y1 * w + x0) * 3u;
    uint i11 = uint(y1 * w + x1) * 3u;

    float3 c00 = float3(buf[i00], buf[i00 + 1u], buf[i00 + 2u]);
    float3 c10 = float3(buf[i10], buf[i10 + 1u], buf[i10 + 2u]);
    float3 c01 = float3(buf[i01], buf[i01 + 1u], buf[i01 + 2u]);
    float3 c11 = float3(buf[i11], buf[i11 + 1u], buf[i11 + 2u]);
    return mix(mix(c00, c10, wx), mix(c01, c11, wx), wy);
}

kernel void vfi_lk_interpolate(
    const device half* f0 [[buffer(0)]],
    const device half* f1 [[buffer(1)]],
    device half* outBuf [[buffer(2)]],
    constant VfiParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    int w = int(p.width);
    int h = int(p.height);
    int cx = int(gid.x);
    int cy = int(gid.y);

    float u = 0.0f, v = 0.0f;
    {
        float sxx = 1e-3f, syy = 1e-3f, sxy = 0.0f, sxt = 0.0f, syt = 0.0f;
        for (int dy = -4; dy <= 4; dy += 2) {
            for (int dx = -4; dx <= 4; dx += 2) {
                int px = cx + dx, py = cy + dy;
                float ix = 0.25f * (luma_at(f0, px + 2, py, w, h) - luma_at(f0, px - 2, py, w, h));
                float iy = 0.25f * (luma_at(f0, px, py + 2, w, h) - luma_at(f0, px, py - 2, w, h));
                float it = luma_at(f1, px, py, w, h) - luma_at(f0, px, py, w, h);
                sxx += ix * ix; syy += iy * iy; sxy += ix * iy; sxt += ix * it; syt += iy * it;
            }
        }
        float det = sxx * syy - sxy * sxy + 1e-5f;
        u = clamp((-syy * sxt + sxy * syt) / det, -10.0f, 10.0f);
        v = clamp(( sxy * sxt - sxx * syt) / det, -10.0f, 10.0f);
    }
    {
        float sxx = 1e-3f, syy = 1e-3f, sxy = 0.0f, sxt = 0.0f, syt = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int px = cx + dx, py = cy + dy;
                float l0 = luma_at(f0, px, py, w, h);
                float ix = 0.5f * (luma_at(f0, px + 1, py, w, h) - luma_at(f0, px - 1, py, w, h));
                float iy = 0.5f * (luma_at(f0, px, py + 1, w, h) - luma_at(f0, px, py - 1, w, h));
                float3 c1w = sample_rgb_bilinear(f1, float(px) + u, float(py) + v, w, h);
                float l1w = 0.2126f * c1w.r + 0.7152f * c1w.g + 0.0722f * c1w.b;
                float it = l1w - l0;
                sxx += ix * ix; syy += iy * iy; sxy += ix * iy; sxt += ix * it; syt += iy * it;
            }
        }
        float det = sxx * syy - sxy * sxy + 1e-5f;
        u = clamp(u + clamp((-syy * sxt + sxy * syt) / det, -3.0f, 3.0f), -12.0f, 12.0f);
        v = clamp(v + clamp(( sxy * sxt - sxx * syt) / det, -3.0f, 3.0f), -12.0f, 12.0f);
    }

    float t = p.t;
    float3 w0 = sample_rgb_bilinear(f0, float(cx) - t * u, float(cy) - t * v, w, h);
    float3 w1 = sample_rgb_bilinear(f1, float(cx) + (1.0f - t) * u, float(cy) + (1.0f - t) * v, w, h);
    uint idx0 = uint(cy * w + cx) * 3u;
    float3 orig0 = float3(f0[idx0], f0[idx0 + 1u], f0[idx0 + 2u]);
    float3 orig1 = float3(f1[idx0], f1[idx0 + 1u], f1[idx0 + 2u]);

    float3 warped = mix(w0, w1, t);
    float3 linear = mix(orig0, orig1, t);
    float err = dot(abs(w0 - w1), float3(0.3333f));
    float occ = clamp(err * 2.5f, 0.0f, 0.45f);
    float3 res = clamp(mix(warped, linear, occ), 0.0f, 1.0f);

    uint oidx = p.out_offset + idx0;
    outBuf[oidx + 0u] = half(res.r);
    outBuf[oidx + 1u] = half(res.g);
    outBuf[oidx + 2u] = half(res.b);
}

// ============================================================================
// Kernel 3A: Spatial Multi-Scale Illumination Field for True SDR -> HDR ITM
// Computes a smooth low-frequency illumination map (1/8 resolution) so the
// HDR pass knows real light sources, sky gradients, specular reflections, and
// shadow cavities instead of blindly scaling every pixel with a flat 1D curve!
// ============================================================================
struct IllumParams {
    uint src_w;
    uint src_h;
    uint illum_w;
    uint illum_h;
    uint batch_offset_elems;
};

inline float3 rec709_to_linear(float3 x) {
    x = clamp(x, 0.0f, 1.0f);
    float3 low = x / 4.5f;
    float3 high = pow(max((x + 0.099f) / 1.099f, 0.0f), 1.0f / 0.45f);
    return select(high, low, x < 0.081f);
}

kernel void itm_build_illum_map(
    const device half* srcBuf [[buffer(0)]],
    device float* illumOut [[buffer(1)]],
    constant IllumParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.illum_w || gid.y >= p.illum_h) return;
    float cx = (float(gid.x) + 0.5f) * (float(p.src_w) / float(p.illum_w));
    float cy = (float(gid.y) + 0.5f) * (float(p.src_h) / float(p.illum_h));

    // Wide spatial Gaussian-weighted average of scene linear luminance
    float sum_y = 0.0f;
    float sum_w = 0.0f;
    float step_x = max(1.0f, float(p.src_w) / float(p.illum_w)) * 1.4f;
    float step_y = max(1.0f, float(p.src_h) / float(p.illum_h)) * 1.4f;
    for (int dy = -3; dy <= 3; ++dy) {
        for (int dx = -3; dx <= 3; ++dx) {
            int sx = clamp(int(round(cx + float(dx) * step_x)), 0, int(p.src_w) - 1);
            int sy = clamp(int(round(cy + float(dy) * step_y)), 0, int(p.src_h) - 1);
            uint idx = p.batch_offset_elems + uint(sy * int(p.src_w) + sx) * 3u;
            float3 rgb = float3(float(srcBuf[idx]), float(srcBuf[idx + 1u]), float(srcBuf[idx + 2u]));
            float3 lin = rec709_to_linear(rgb);
            float y = 0.2126f * lin.r + 0.7152f * lin.g + 0.0722f * lin.b;
            float w = exp(-0.14f * float(dx * dx + dy * dy));
            sum_y += y * w;
            sum_w += w;
        }
    }
    illumOut[gid.y * p.illum_w + gid.x] = sum_y / max(sum_w, 1e-5f);
}

// ============================================================================
// Shared True SDR -> HDR (up to 1000 nits) & Wide-Gamut Transfer Science
// color_space:
//   0 = hdr10-pq   (True 10-bit Rec.2020 SMPTE ST.2084 PQ, 1000 nits peak)
//   1 = hdr-hlg    (True 10-bit Rec.2020 BT.2100 HLG)
//   2 = apple-log  (10-bit Rec.2020 Apple Log)
//   3 = davinci-wg (10-bit DaVinci Wide Gamut + DaVinci Intermediate)
//   4 = rec709     (Enhanced Rec.709 SDR)
// ============================================================================
struct FusedPostParams {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
    uint illum_w;
    uint illum_h;
    uint batch_offset_elems;
    int color_space;
    float itm_strength;      // 0..1
    float ema_hi;            // temporally smoothed highlight anchor
    float grain;             // 0..1
    float fast_detail;       // >0 enables edge-aware sharpening when VSR is Metal-only
    uint frame_seed;
    uint chroma_sub_y;       // 2 for p010le, 1 for p210le
    int view_mode;           // Preview only: 0=raw Log/PQ, 1=display-mapped HDR/LUT preview
};

inline float4 catmull_rom_w(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return float4(
        -0.5f * t3 + t2 - 0.5f * t,
         1.5f * t3 - 2.5f * t2 + 1.0f,
        -1.5f * t3 + 2.0f * t2 + 0.5f * t,
         0.5f * t3 - 0.5f * t2
    );
}

inline float3 load_src_rgb(const device half* src, uint base, int x, int y, int w, int h) {
    int cx = clamp(x, 0, w - 1);
    int cy = clamp(y, 0, h - 1);
    uint idx = base + uint(cy * w + cx) * 3u;
    return float3(float(src[idx]), float(src[idx + 1u]), float(src[idx + 2u]));
}

inline float3 sample_catmull_rom(
    const device half* src, uint base, float fx, float fy, int w, int h
) {
    int ix = int(floor(fx));
    int iy = int(floor(fy));
    float4 wx = catmull_rom_w(fx - float(ix));
    float4 wy = catmull_rom_w(fy - float(iy));

    float3 sum = float3(0.0f);
    for (int j = -1; j <= 2; ++j) {
        float3 row =
            load_src_rgb(src, base, ix - 1, iy + j, w, h) * wx.x +
            load_src_rgb(src, base, ix + 0, iy + j, w, h) * wx.y +
            load_src_rgb(src, base, ix + 1, iy + j, w, h) * wx.z +
            load_src_rgb(src, base, ix + 2, iy + j, w, h) * wx.w;
        sum += row * wy[j + 1];
    }
    return clamp(sum, 0.0f, 1.0f);
}

inline float sample_illum_bilinear(const device float* illum, uint iw, uint ih, float u, float v) {
    float fx = clamp(u * float(iw) - 0.5f, 0.0f, float(iw - 1));
    float fy = clamp(v * float(ih) - 0.5f, 0.0f, float(ih - 1));
    int x0 = int(floor(fx)), y0 = int(floor(fy));
    int x1 = min(x0 + 1, int(iw) - 1), y1 = min(y0 + 1, int(ih) - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    float a = illum[uint(y0) * iw + uint(x0)];
    float b = illum[uint(y0) * iw + uint(x1)];
    float c = illum[uint(y1) * iw + uint(x0)];
    float d = illum[uint(y1) * iw + uint(x1)];
    return mix(mix(a, b, wx), mix(c, d, wx), wy);
}

inline float hash_u01(uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word) * (1.0f / 4294967296.0f);
}

// Official SMPTE ST.2084 PQ OETF (input: linear luminance normalized so 1.0 = 100 nits, peak 100.0 = 10000 nits)
inline float3 encode_pq_st2084(float3 lin_100nit) {
    const float m1 = 0.1593017578125f;
    const float m2 = 78.84375f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    // Map 1.0 = 100 nits -> Y = lin_100nit * (100 / 10000) = lin_100nit * 0.01
    // Use 203 nits diffuse white reference (ITU-R BT.2408 standard for HDR TV/monitors!)
    float3 Y = clamp(lin_100nit * (203.0f / 10000.0f), 0.0f, 1.0f);
    float3 Ym1 = pow(max(Y, 1e-7f), m1);
    float3 num = c1 + c2 * Ym1;
    float3 den = 1.0f + c3 * Ym1;
    return clamp(pow(num / den, m2), 0.0f, 1.0f);
}

// Official ITU-R BT.2100 HLG OETF (input: scene linear where 1.0 = diffuse white, peak ~5.0)
inline float3 encode_hlg(float3 lin) {
    const float a = 0.17883277f;
    const float b = 0.28466892f;
    const float c = 0.55991073f;
    // Normalize 1000-nit HDR range (~5.0 linear above diffuse white) into [0, 1] HLG scene domain
    float3 e = clamp(lin / 4.0f, 0.0f, 1.0f);
    float3 low = sqrt(3.0f * e);
    float3 high = a * log(max(12.0f * e - b, 1e-6f)) + c;
    return clamp(select(high, low, e <= (1.0f / 12.0f)), 0.0f, 1.0f);
}

inline float3 encode_apple_log(float3 r) {
    const float r0 = -0.05641088f, rt = 0.01f, c = 47.28711236f;
    const float beta = 0.00964052f, gamma = 0.08550479f, delta = 0.69336945f;
    float3 quad = c * pow(max(r - r0, 0.0f), 2.0f);
    float3 logp = gamma * log2(max(r + beta, 1e-6f)) + delta;
    float3 out = select(logp, quad, r < rt);
    return clamp(select(out, float3(0.0f), r < r0), 0.0f, 1.0f);
}

inline float3 encode_davinci_intermediate(float3 x) {
    const float A = 0.0075f, B = 7.0f, C = 0.07329248f, M = 10.44426855f, LIN_CUT = 0.00262409f;
    float3 linp = x * M;
    float3 logp = (log2(max(x + A, 1e-6f)) + B) * C;
    return clamp(select(logp, linp, x <= LIN_CUT), 0.0f, 1.0f);
}

inline float3 encode_rec709(float3 x) {
    x = clamp(x, 0.0f, 1.0f);
    float3 low = 4.5f * x;
    float3 high = 1.099f * pow(max(x, 1e-6f), 0.45f) - 0.099f;
    return clamp(select(high, low, x < 0.018f), 0.0f, 1.0f);
}

// ACES Filmic display tone-map for crisp SDR screen preview of true HDR linear light
inline float3 aces_display_preview(float3 hdr_lin_709) {
    // Exposure tuned so 1.0 stays rich while expanded 2.0..6.0 HDR highlights roll off luminously!
    float3 x = max(hdr_lin_709 * 0.92f, 0.0f);
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    float3 mapped = clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
    return encode_rec709(mapped);
}

inline float3 rec709_to_rec2020(float3 lin) {
    return float3(
        0.6274039f * lin.r + 0.3292830f * lin.g + 0.0433131f * lin.b,
        0.0690973f * lin.r + 0.9195404f * lin.g + 0.0113623f * lin.b,
        0.0163914f * lin.r + 0.0880133f * lin.g + 0.8955953f * lin.b
    );
}

// Core True Spatial SDR -> Linear HDR Reconstruction (used identically by Export AND Live Preview!)
inline float3 reconstruct_hdr_linear(
    const device half* src,
    const device float* illumMap,
    constant FusedPostParams& p,
    uint px,
    uint py
) {
    int sw = int(p.src_w);
    int sh = int(p.src_h);
    float3 rgb;

    if (p.src_w == p.dst_w && p.src_h == p.dst_h) {
        rgb = load_src_rgb(src, p.batch_offset_elems, int(px), int(py), sw, sh);
    } else {
        float fx = (float(px) + 0.5f) * (float(sw) / float(p.dst_w)) - 0.5f;
        float fy = (float(py) + 0.5f) * (float(sh) / float(p.dst_h)) - 0.5f;
        rgb = sample_catmull_rom(src, p.batch_offset_elems, fx, fy, sw, sh);
    }

    if (p.fast_detail > 1e-4f) {
        float sx = (float(px) + 0.5f) * (float(sw) / float(p.dst_w)) - 0.5f;
        float sy = (float(py) + 0.5f) * (float(sh) / float(p.dst_h)) - 0.5f;
        int ix = int(round(sx)), iy = int(round(sy));
        float3 avg = 0.25f * (
            load_src_rgb(src, p.batch_offset_elems, ix - 1, iy, sw, sh) +
            load_src_rgb(src, p.batch_offset_elems, ix + 1, iy, sw, sh) +
            load_src_rgb(src, p.batch_offset_elems, ix, iy - 1, sw, sh) +
            load_src_rgb(src, p.batch_offset_elems, ix, iy + 1, sw, sh)
        );
        float3 detail = tanh((rgb - avg) * 4.5f) * 0.25f;
        rgb = clamp(rgb + detail * p.fast_detail, 0.0f, 1.0f);
    }

    // Smooth-region micro-deband before expanding 8-bit SDR
    uint hseed = px * 1973u + py * 9277u + p.frame_seed * 26699u;
    float d0 = (hash_u01(hseed + 1u) - hash_u01(hseed + 2u)) * (0.65f / 255.0f);
    rgb = clamp(rgb + float3(d0), 0.0f, 1.0f);

    float3 lin = rec709_to_linear(rgb);
    if (p.itm_strength <= 1e-4f) {
        return lin;
    }

    float u = (float(px) + 0.5f) / float(p.dst_w);
    float v = (float(py) + 0.5f) / float(p.dst_h);
    float y_illum = sample_illum_bilinear(illumMap, p.illum_w, p.illum_h, u, v);

    float y = 0.2126f * lin.r + 0.7152f * lin.g + 0.0722f * lin.b;
    float y_safe = max(y, 1e-6f);
    float str = p.itm_strength;

    // 1. Spatial Local Contrast & Dehaze Separation (Retinex-inspired):
    //    Separates true shadow depth from flat hazy SDR compression!
    float local_ratio = (y + 0.04f) / (y_illum + 0.04f);
    float contrast_gain = pow(clamp(local_ratio, 0.55f, 1.85f), 0.32f * str);
    // Anchor deep blacks slightly deeper when input is hazy grey, without crushing true shadows
    float black_anchor = mix(1.0f, smoothstep(0.0f, 0.14f, y) * 0.24f + 0.76f, str * 0.65f);
    float y_mid = y * contrast_gain * black_anchor;

    // 2. Spatial Gain-Map Highlight Expansion (SDR 100 nits -> HDR up to ~5x-6x linear / 1000+ nits):
    //    Bright sources & specular reflections surrounded by luminous areas lift smoothly into HDR!
    const float knee = 0.48f;
    float excess = max(y_mid - knee, 0.0f) / (1.0f - knee);
    float halo_weight = 0.55f + 0.45f * smoothstep(0.22f, 0.85f, y_illum);
    float peak_boost = 4.2f * str * halo_weight * (0.60f + 0.40f * p.ema_hi);
    float expanded_y = y_mid + peak_boost * pow(excess, 2.05f);

    float gain = expanded_y / y_safe;
    float3 hdr = lin * gain;

    // 3. Natural Wide-Gamut Chroma Vibrance (Rec.709 -> Wide Gamut richness, protecting skin & speculars)
    float chroma_boost = 1.0f + 0.18f * str * smoothstep(0.03f, 0.25f, expanded_y) * (1.0f - smoothstep(1.2f, 3.8f, expanded_y));
    hdr = mix(float3(expanded_y), hdr, chroma_boost);

    // 4. Physically plausible specular roll-off desaturation at very high HDR nit levels
    float spec_desat = clamp((expanded_y - 2.2f) / 4.5f, 0.0f, 0.28f);
    hdr = mix(hdr, float3(expanded_y), spec_desat);

    return max(hdr, float3(0.0f));
}

inline float3 apply_output_encoding(float3 hdr_lin_709, constant FusedPostParams& p, uint px, uint py, bool for_display_preview) {
    float3 encoded;
    if (for_display_preview && p.view_mode == 1) {
        // True HDR/Log Display Preview: shows the real expanded dynamic range, contrast & color!
        encoded = aces_display_preview(hdr_lin_709);
    } else if (p.color_space == 0) {
        // True HDR10 (Rec.2020 + SMPTE ST.2084 PQ)
        encoded = encode_pq_st2084(rec709_to_rec2020(hdr_lin_709));
    } else if (p.color_space == 1) {
        // True HDR HLG (Rec.2020 + BT.2100 HLG)
        encoded = encode_hlg(rec709_to_rec2020(hdr_lin_709));
    } else if (p.color_space == 2) {
        // Apple Log (Rec.2020)
        encoded = encode_apple_log(rec709_to_rec2020(hdr_lin_709));
    } else if (p.color_space == 3) {
        // DaVinci Wide Gamut + DaVinci Intermediate
        float3 dwg = float3(
            0.4945036f * hdr_lin_709.r + 0.3407740f * hdr_lin_709.g + 0.1647224f * hdr_lin_709.b,
            0.0677995f * hdr_lin_709.r + 0.8229771f * hdr_lin_709.g + 0.1092234f * hdr_lin_709.b,
            0.0176071f * hdr_lin_709.r + 0.1066847f * hdr_lin_709.g + 0.8757082f * hdr_lin_709.b
        );
        encoded = encode_davinci_intermediate(dwg);
    } else {
        // Enhanced Rec.709 SDR
        encoded = aces_display_preview(hdr_lin_709);
    }

    uint hseed = px * 1973u + py * 9277u + p.frame_seed * 26699u;
    if (p.grain > 1e-4f) {
        float g_luma = (hash_u01(hseed + 11u) + hash_u01(hseed + 13u) - 1.0f) * 1.22f;
        float3 g_chr = float3(
            hash_u01(hseed + 17u) - 0.5f,
            hash_u01(hseed + 19u) - 0.5f,
            hash_u01(hseed + 23u) - 0.5f
        ) * 2.0f;
        float3 mid_w = 4.0f * encoded * (1.0f - encoded);
        float sigma = 0.011f * p.grain;
        encoded += (0.8f * float3(g_luma) + 0.2f * g_chr) * sigma * (0.35f + 0.65f * mid_w);
    }

    // 10-bit TPDF dithering
    float3 tpdf = float3(
        hash_u01(hseed + 31u) - hash_u01(hseed + 37u),
        hash_u01(hseed + 41u) - hash_u01(hseed + 43u),
        hash_u01(hseed + 47u) - hash_u01(hseed + 53u)
    ) / 1023.0f;
    return clamp(encoded + tpdf, 0.0f, 1.0f);
}

inline float3 rgb_to_ycbcr(float3 rgb, bool use_bt2020) {
    float kr = use_bt2020 ? 0.2627f : 0.2126f;
    float kb = use_bt2020 ? 0.0593f : 0.0722f;
    float kg = 1.0f - kr - kb;
    float y  = kr * rgb.r + kg * rgb.g + kb * rgb.b;
    float cb = (rgb.b - y) / (2.0f * (1.0f - kb));
    float cr = (rgb.r - y) / (2.0f * (1.0f - kr));
    return float3(y, cb, cr);
}

inline float pack_p010_y(float y) {
    uint y10 = uint(clamp(round(64.0f + 876.0f * y), 64.0f, 940.0f));
    return float(y10 << 6u) / 65535.0f;
}

inline float2 pack_p010_uv(float cb, float cr) {
    uint cb10 = uint(clamp(round(512.0f + 896.0f * cb), 64.0f, 960.0f));
    uint cr10 = uint(clamp(round(512.0f + 896.0f * cr), 64.0f, 960.0f));
    return float2(float(cb10 << 6u) / 65535.0f, float(cr10 << 6u) / 65535.0f);
}

// ============================================================================
// Kernel 3B: Export Fused Shader -> Zero-Copy P010/P210 VideoToolbox IOSurface
// ============================================================================
kernel void fused_resize_itm_log_yuv10(
    const device half* srcBuf [[buffer(0)]],
    const device float* illumMap [[buffer(1)]],
    constant FusedPostParams& p [[buffer(2)]],
    texture2d<float, access::write> yTex [[texture(0)]],
    texture2d<float, access::write> uvTex [[texture(1)]],
    uint2 cid [[thread_position_in_grid]]
) {
    uint uv_w = p.dst_w / 2u;
    uint uv_h = p.dst_h / p.chroma_sub_y;
    if (cid.x >= uv_w || cid.y >= uv_h) return;

    bool use_bt2020 = (p.color_space != 4);
    uint x0 = cid.x * 2u;
    uint y0 = cid.y * p.chroma_sub_y;

    float3 rgb00 = apply_output_encoding(reconstruct_hdr_linear(srcBuf, illumMap, p, x0, y0), p, x0, y0, false);
    float3 rgb10 = apply_output_encoding(reconstruct_hdr_linear(srcBuf, illumMap, p, min(x0 + 1u, p.dst_w - 1u), y0), p, x0 + 1u, y0, false);
    float3 ycc00 = rgb_to_ycbcr(rgb00, use_bt2020);
    float3 ycc10 = rgb_to_ycbcr(rgb10, use_bt2020);

    yTex.write(float4(pack_p010_y(ycc00.x), 0.0f, 0.0f, 1.0f), uint2(x0, y0));
    yTex.write(float4(pack_p010_y(ycc10.x), 0.0f, 0.0f, 1.0f), uint2(x0 + 1u, y0));

    float2 cbcr;
    if (p.chroma_sub_y == 2u) {
        uint y1 = min(y0 + 1u, p.dst_h - 1u);
        float3 rgb01 = apply_output_encoding(reconstruct_hdr_linear(srcBuf, illumMap, p, x0, y1), p, x0, y1, false);
        float3 rgb11 = apply_output_encoding(reconstruct_hdr_linear(srcBuf, illumMap, p, min(x0 + 1u, p.dst_w - 1u), y1), p, x0 + 1u, y1, false);
        float3 ycc01 = rgb_to_ycbcr(rgb01, use_bt2020);
        float3 ycc11 = rgb_to_ycbcr(rgb11, use_bt2020);
        yTex.write(float4(pack_p010_y(ycc01.x), 0.0f, 0.0f, 1.0f), uint2(x0, y1));
        yTex.write(float4(pack_p010_y(ycc11.x), 0.0f, 0.0f, 1.0f), uint2(x0 + 1u, y1));
        cbcr = 0.25f * (ycc00.yz + ycc10.yz + ycc01.yz + ycc11.yz);
    } else {
        cbcr = 0.5f * (ycc00.yz + ycc10.yz);
    }

    float2 packed_uv = pack_p010_uv(cbcr.x, cbcr.y);
    uvTex.write(float4(packed_uv.x, packed_uv.y, 0.0f, 1.0f), cid);
}

// ============================================================================
// Kernel 4: Real-Time Preview Shader -> RGBA8 Buffer for Live Split-Screen
// ============================================================================
kernel void fused_preview_rgba8(
    const device half* srcBuf [[buffer(0)]],
    const device float* illumMap [[buffer(1)]],
    constant FusedPostParams& p [[buffer(2)]],
    device uchar4* rgbaOut [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    float3 hdr_lin = reconstruct_hdr_linear(srcBuf, illumMap, p, gid.x, gid.y);
    float3 rgb = apply_output_encoding(hdr_lin, p, gid.x, gid.y, true);
    uint idx = gid.y * p.dst_w + gid.x;
    rgbaOut[idx] = uchar4(
        uchar(clamp(round(rgb.r * 255.0f), 0.0f, 255.0f)),
        uchar(clamp(round(rgb.g * 255.0f), 0.0f, 255.0f)),
        uchar(clamp(round(rgb.b * 255.0f), 0.0f, 255.0f)),
        255
    );
}
