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
// Kernel 2A-D: True 4-Level Multi-Scale Pyramid Bidirectional Optical Flow VFI
// Tracks fast motion up to +/- 64 px/frame with forward-backward occlusion mask
// ============================================================================
struct PyrSizeParams {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
};

kernel void vfi_rgb_to_luma(
    const device half* rgb [[buffer(0)]],
    device float* luma [[buffer(1)]],
    constant PyrSizeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;
    uint idx = (gid.y * p.src_w + gid.x) * 3u;
    float y = 0.2126f * float(rgb[idx]) + 0.7152f * float(rgb[idx + 1u]) + 0.0722f * float(rgb[idx + 2u]);
    luma[gid.y * p.src_w + gid.x] = y;
}

kernel void vfi_downsample_2x(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PyrSizeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    int sx = int(gid.x * 2u);
    int sy = int(gid.y * 2u);
    int sw = int(p.src_w);
    int sh = int(p.src_h);
    // 4x4 Tent/Gaussian downsample avoids spatial aliasing on coarse pyramid levels
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int dy = -1; dy <= 2; ++dy) {
        int cy = clamp(sy + dy, 0, sh - 1);
        float wy = (dy == 0 || dy == 1) ? 0.375f : 0.125f;
        for (int dx = -1; dx <= 2; ++dx) {
            int cx = clamp(sx + dx, 0, sw - 1);
            float wx = (dx == 0 || dx == 1) ? 0.375f : 0.125f;
            sum += src[uint(cy * sw + cx)] * (wx * wy);
            wsum += wx * wy;
        }
    }
    dst[gid.y * p.dst_w + gid.x] = sum / max(wsum, 1e-5f);
}

inline float sample_luma_bilinear(const device float* img, float fx, float fy, int w, int h) {
    float x = clamp(fx, 0.0f, float(w - 1));
    float y = clamp(fy, 0.0f, float(h - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float wx = x - float(x0), wy = y - float(y0);
    float a = img[uint(y0 * w + x0)];
    float b = img[uint(y0 * w + x1)];
    float c = img[uint(y1 * w + x0)];
    float d = img[uint(y1 * w + x1)];
    return mix(mix(a, b, wx), mix(c, d, wx), wy);
}

inline float2 sample_flow_bilinear(const device float2* fl, float fx, float fy, int w, int h) {
    float x = clamp(fx, 0.0f, float(w - 1));
    float y = clamp(fy, 0.0f, float(h - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float wx = x - float(x0), wy = y - float(y0);
    float2 a = fl[uint(y0 * w + x0)];
    float2 b = fl[uint(y0 * w + x1)];
    float2 c = fl[uint(y1 * w + x0)];
    float2 d = fl[uint(y1 * w + x1)];
    return mix(mix(a, b, wx), mix(c, d, wx), wy);
}

struct FlowLevelParams {
    uint w;
    uint h;
    uint prev_w;
    uint prev_h;
    int has_prev;
};

kernel void vfi_lk_level(
    const device float* l0 [[buffer(0)]],
    const device float* l1 [[buffer(1)]],
    const device float2* prevFlow [[buffer(2)]],
    device float2* outFlow [[buffer(3)]],
    constant FlowLevelParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    int w = int(p.w), h = int(p.h);
    int cx = int(gid.x), cy = int(gid.y);

    float2 flow = float2(0.0f);
    if (p.has_prev != 0) {
        float px = (float(cx) + 0.5f) * (float(p.prev_w) / float(p.w)) - 0.5f;
        float py = (float(cy) + 0.5f) * (float(p.prev_h) / float(p.h)) - 0.5f;
        flow = sample_flow_bilinear(prevFlow, px, py, int(p.prev_w), int(p.prev_h)) * 2.0f;
    }

    // 2 Gauss-Newton Lucas-Kanade iterations over 7x7 Gaussian-weighted window
    for (int iter = 0; iter < 2; ++iter) {
        float sxx = 4e-4f, syy = 4e-4f, sxy = 0.0f, sxt = 0.0f, syt = 0.0f;
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                int x = clamp(cx + dx, 0, w - 1);
                int y = clamp(cy + dy, 0, h - 1);
                float gw = exp(-0.14f * float(dx * dx + dy * dy));
                float i0 = l0[uint(y * w + x)];
                float ix = 0.5f * (l0[uint(y * w + min(x + 1, w - 1))] - l0[uint(y * w + max(x - 1, 0))]);
                float iy = 0.5f * (l0[uint(min(y + 1, h - 1) * w + x)] - l0[uint(max(y - 1, 0) * w + x)]);
                float i1w = sample_luma_bilinear(l1, float(x) + flow.x, float(y) + flow.y, w, h);
                float it = i1w - i0;
                sxx += gw * ix * ix;
                syy += gw * iy * iy;
                sxy += gw * ix * iy;
                sxt += gw * ix * it;
                syt += gw * iy * it;
            }
        }
        float det = sxx * syy - sxy * sxy + 2e-5f;
        float du = clamp((-syy * sxt + sxy * syt) / det, -4.5f, 4.5f);
        float dv = clamp(( sxy * sxt - sxx * syt) / det, -4.5f, 4.5f);
        flow += float2(du, dv);
    }

    outFlow[gid.y * p.w + gid.x] = clamp(flow, float2(-64.0f), float2(64.0f));
}

kernel void vfi_smooth_flow(
    const device float2* inFlow [[buffer(0)]],
    device float2* outFlow [[buffer(1)]],
    constant PyrSizeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;
    int w = int(p.src_w), h = int(p.src_h);
    int cx = int(gid.x), cy = int(gid.y);
    float2 center = inFlow[uint(cy * w + cx)];
    float2 acc = float2(0.0f);
    float wsum = 0.0f;
    // Edge-preserving bilateral flow smoothing (keeps sharp object motion boundaries!)
    for (int dy = -2; dy <= 2; ++dy) {
        int y = clamp(cy + dy, 0, h - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int x = clamp(cx + dx, 0, w - 1);
            float2 v = inFlow[uint(y * w + x)];
            float d2 = dot(v - center, v - center);
            float wt = exp(-0.22f * float(dx * dx + dy * dy) - 0.15f * d2);
            acc += v * wt;
            wsum += wt;
        }
    }
    outFlow[gid.y * p.src_w + gid.x] = acc / max(wsum, 1e-5f);
}

struct VfiWarpParams {
    uint width;
    uint height;
    float t;
    uint out_offset;
};

inline float3 sample_rgb_bilinear(const device half* buf, float fx, float fy, int w, int h) {
    float x = clamp(fx, 0.0f, float(w - 1));
    float y = clamp(fy, 0.0f, float(h - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float wx = x - float(x0), wy = y - float(y0);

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

kernel void vfi_warp_blend(
    const device half* f0 [[buffer(0)]],
    const device half* f1 [[buffer(1)]],
    const device float2* flow01 [[buffer(2)]],
    const device float2* flow10 [[buffer(3)]],
    device half* outBuf [[buffer(4)]],
    constant VfiWarpParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    int w = int(p.width), h = int(p.height);
    float cx = float(gid.x), cy = float(gid.y);
    uint pxIdx = gid.y * p.width + gid.x;

    // Symmetric bidirectional flow estimate at intermediate time t
    float2 f01 = flow01[pxIdx];
    float2 f10 = flow10[pxIdx];
    float2 sym = 0.5f * (f01 - f10);

    float t = p.t;
    float2 pos0 = float2(cx, cy) - t * sym;
    float2 pos1 = float2(cx, cy) + (1.0f - t) * sym;

    float3 c0 = sample_rgb_bilinear(f0, pos0.x, pos0.y, w, h);
    float3 c1 = sample_rgb_bilinear(f1, pos1.x, pos1.y, w, h);

    // Forward-backward flow consistency + photometric error -> clean occlusion mask
    float2 fb = f01 + sample_flow_bilinear(flow10, cx + f01.x, cy + f01.y, w, h);
    float fb_err = length(fb);
    float photo_err = dot(abs(c0 - c1), float3(0.3333f));

    // When occluded, favor whichever frame is temporally closer instead of ghosting!
    float occ = clamp(photo_err * 2.2f + fb_err * 0.08f, 0.0f, 1.0f);
    float w_t = mix(t, t < 0.5f ? 0.0f : 1.0f, occ * 0.65f);
    float3 res = clamp(mix(c0, c1, w_t), 0.0f, 1.0f);

    uint oidx = p.out_offset + pxIdx * 3u;
    outBuf[oidx + 0u] = half(res.r);
    outBuf[oidx + 1u] = half(res.g);
    outBuf[oidx + 2u] = half(res.b);
}

// ============================================================================
// Kernel 3A: Spatial Multi-Scale Illumination Field for True SDR -> HDR ITM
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
//   4 = rec709     (Untouched Rec.709 SDR passthrough when itm_strength == 0)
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
    float itm_strength;
    float ema_hi;
    float grain;
    float fast_detail;
    uint frame_seed;
    uint chroma_sub_y;
    int view_mode;       // Preview only: 0=raw Log/PQ, 1=display-mapped HDR/LUT preview
    int use_ai_gainmap;  // 0=Metal spatial illumination map, 1=MLX GMNet AI Gain Map
    float ai_log2_peak;  // log2(5.0) = 2.3219 for realworld 1015-nit; log2(8.0) = 3.0 for cinema 800-nit
    int bit_depth_8;     // 0=10-bit P010/P210 output, 1=8-bit NV12 output (for H.264)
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
    int ix = int(floor(fx)), iy = int(floor(fy));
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
    return mix(
        mix(illum[uint(y0) * iw + uint(x0)], illum[uint(y0) * iw + uint(x1)], wx),
        mix(illum[uint(y1) * iw + uint(x0)], illum[uint(y1) * iw + uint(x1)], wx),
        wy
    );
}

inline float hash_u01(uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word) * (1.0f / 4294967296.0f);
}

inline float3 encode_pq_st2084(float3 lin_100nit) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f;
    const float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float3 Y = clamp(lin_100nit * (203.0f / 10000.0f), 0.0f, 1.0f);
    float3 Ym1 = pow(max(Y, 1e-7f), m1);
    return clamp(pow((c1 + c2 * Ym1) / (1.0f + c3 * Ym1), m2), 0.0f, 1.0f);
}

inline float3 encode_hlg(float3 lin) {
    const float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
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

// Cinematic display tone-map for SDR monitor preview of true expanded HDR linear light
inline float3 hdr_display_preview(float3 hdr_lin_709) {
    // Soft AgX-like shoulder so 1.0..5.0 HDR highlights glow brightly & cleanly without darkening midtones
    float3 x = max(hdr_lin_709 * 1.08f, 0.0f);
    float3 mapped = x / (1.0f + 0.22f * x);
    // Gentle S-curve micro-contrast in display space
    float3 sdr = encode_rec709(clamp(mapped, 0.0f, 1.0f));
    return clamp(sdr, 0.0f, 1.0f);
}

inline float3 rec709_to_rec2020(float3 lin) {
    return float3(
        0.6274039f * lin.r + 0.3292830f * lin.g + 0.0433131f * lin.b,
        0.0690973f * lin.r + 0.9195404f * lin.g + 0.0113623f * lin.b,
        0.0163914f * lin.r + 0.0880133f * lin.g + 0.8955953f * lin.b
    );
}

inline float sample_ai_gainmap_edge_aware(
    const device float* qgmMap,
    const device half* src,
    uint base,
    uint iw, uint ih,
    int sw, int sh,
    float u, float v,
    float centerLuma
) {
    float fx = clamp(u * float(iw) - 0.5f, 0.0f, float(iw - 1));
    float fy = clamp(v * float(ih) - 0.5f, 0.0f, float(ih - 1));
    int x0 = int(round(fx));
    int y0 = int(round(fy));
    // 3x3 Joint Bilateral Upsample guided by high-res luminance to keep razor-sharp highlight edges (zero halo!)
    float sum_g = 0.0f;
    float sum_w = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int gy = clamp(y0 + dy, 0, int(ih) - 1);
        int sy = clamp(int(round(((float(gy) + 0.5f) / float(ih)) * float(sh) - 0.5f)), 0, sh - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int gx = clamp(x0 + dx, 0, int(iw) - 1);
            int sx = clamp(int(round(((float(gx) + 0.5f) / float(iw)) * float(sw) - 0.5f)), 0, sw - 1);
            float gval = qgmMap[uint(gy) * iw + uint(gx)];
            float3 nrgb = load_src_rgb(src, base, sx, sy, sw, sh);
            float nluma = 0.2126f * nrgb.r + 0.7152f * nrgb.g + 0.0722f * nrgb.b;
            float dist2 = float((float(gx) - fx) * (float(gx) - fx) + (float(gy) - fy) * (float(gy) - fy));
            float ldiff = nluma - centerLuma;
            float w = exp(-0.65f * dist2 - 18.0f * ldiff * ldiff);
            sum_g += gval * w;
            sum_w += w;
        }
    }
    return sum_w > 1e-5f ? (sum_g / sum_w) : sample_illum_bilinear(qgmMap, iw, ih, u, v);
}

inline float3 reconstruct_hdr_linear(
    const device half* src,
    const device float* illumMap,
    constant FusedPostParams& p,
    uint px,
    uint py
) {
    int sw = int(p.src_w), sh = int(p.src_h);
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
        float3 detail = tanh((rgb - avg) * 5.0f) * 0.25f;
        rgb = clamp(rgb + detail * p.fast_detail, 0.0f, 1.0f);
    }

    if (p.itm_strength <= 1e-4f) {
        return rec709_to_linear(rgb);
    }

    uint hseed = px * 1973u + py * 9277u + p.frame_seed * 26699u;
    float d0 = (hash_u01(hseed + 1u) - hash_u01(hseed + 2u)) * (0.65f / 255.0f);
    rgb = clamp(rgb + float3(d0), 0.0f, 1.0f);

    float u = (float(px) + 0.5f) / float(p.dst_w);
    float v = (float(py) + 0.5f) / float(p.dst_h);
    float str = p.itm_strength;

    // ------------------------------------------------------------------------
    // PATH A: REAL AI NEURAL ITM (ICLR 2025 GMNet BF16 Gain Map -> Linear HDR)
    // ------------------------------------------------------------------------
    if (p.use_ai_gainmap != 0) {
        float centerLuma = 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
        float qgm = sample_ai_gainmap_edge_aware(
            illumMap, src, p.batch_offset_elems, p.illum_w, p.illum_h, sw, sh, u, v, centerLuma
        );
        // Official GMNet physical formula: Linear_HDR = (SDR ^ 2.2) * 2^(qgm * log2(peak) * strength)
        float3 sdr_lin = pow(max(rgb, float3(0.0f)), float3(2.2f));
        float gain = exp2(clamp(qgm, 0.0f, 1.0f) * p.ai_log2_peak * str);
        float3 hdr = sdr_lin * gain;
        // Subtle natural gamut headroom preservation for bright speculars
        float hy = 0.2126f * hdr.r + 0.7152f * hdr.g + 0.0722f * hdr.b;
        float spec_desat = clamp((hy - 3.2f) / 6.0f, 0.0f, 0.18f);
        hdr = mix(hdr, float3(hy), spec_desat);
        return max(hdr, float3(0.0f));
    }

    // ------------------------------------------------------------------------
    // PATH B: FAST METAL 2-PASS SPATIAL ILLUMINATION HEURISTIC
    // ------------------------------------------------------------------------
    float3 lin = rec709_to_linear(rgb);
    float y_illum = sample_illum_bilinear(illumMap, p.illum_w, p.illum_h, u, v);

    float y = 0.2126f * lin.r + 0.7152f * lin.g + 0.0722f * lin.b;
    float y_safe = max(y, 1e-6f);

    // 1. Spatial Local Contrast & Dehaze Separation
    float local_ratio = (y + 0.035f) / (y_illum + 0.035f);
    float contrast_gain = pow(clamp(local_ratio, 0.50f, 2.00f), 0.42f * str);
    float black_anchor = mix(1.0f, smoothstep(0.0f, 0.16f, y) * 0.32f + 0.68f, str * 0.78f);
    float y_mid = y * contrast_gain * black_anchor;

    // 2. Spatial Gain-Map Highlight Expansion (100 nit -> 1000 nit HDR headroom)
    const float knee = 0.44f;
    float excess = max(y_mid - knee, 0.0f) / (1.0f - knee);
    float halo_weight = 0.55f + 0.45f * smoothstep(0.20f, 0.85f, y_illum);
    float peak_boost = 4.6f * str * halo_weight * (0.60f + 0.40f * p.ema_hi);
    float expanded_y = y_mid + peak_boost * pow(excess, 1.95f);

    float3 hdr = lin * (expanded_y / y_safe);

    // 3. Wide-Gamut Natural Chroma Vibrance
    float chroma_boost = 1.0f + 0.24f * str * smoothstep(0.03f, 0.22f, expanded_y) * (1.0f - smoothstep(1.4f, 4.2f, expanded_y));
    hdr = mix(float3(expanded_y), hdr, chroma_boost);

    // 4. Specular Highlight Roll-off Desaturation
    float spec_desat = clamp((expanded_y - 2.4f) / 4.5f, 0.0f, 0.26f);
    hdr = mix(hdr, float3(expanded_y), spec_desat);

    return max(hdr, float3(0.0f));
}

inline float3 apply_output_encoding(float3 hdr_lin_709, constant FusedPostParams& p, uint px, uint py, bool for_display_preview) {
    // Untouched Rec.709 passthrough (used for "Before" original preview!)
    if (p.color_space == 4 && p.itm_strength <= 1e-4f) {
        return encode_rec709(hdr_lin_709);
    }

    float3 encoded;
    if (for_display_preview && p.view_mode == 1) {
        encoded = hdr_display_preview(hdr_lin_709);
    } else if (p.color_space == 0) {
        encoded = encode_pq_st2084(rec709_to_rec2020(hdr_lin_709));
    } else if (p.color_space == 1) {
        encoded = encode_hlg(rec709_to_rec2020(hdr_lin_709));
    } else if (p.color_space == 2) {
        encoded = encode_apple_log(rec709_to_rec2020(hdr_lin_709));
    } else if (p.color_space == 3) {
        float3 dwg = float3(
            0.4945036f * hdr_lin_709.r + 0.3407740f * hdr_lin_709.g + 0.1647224f * hdr_lin_709.b,
            0.0677995f * hdr_lin_709.r + 0.8229771f * hdr_lin_709.g + 0.1092234f * hdr_lin_709.b,
            0.0176071f * hdr_lin_709.r + 0.1066847f * hdr_lin_709.g + 0.8757082f * hdr_lin_709.b
        );
        encoded = encode_davinci_intermediate(dwg);
    } else {
        encoded = hdr_display_preview(hdr_lin_709);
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

inline float pack_luma(float y, int bit_depth_8) {
    if (bit_depth_8 != 0) {
        return clamp(round(16.0f + 219.0f * y), 16.0f, 235.0f) / 255.0f;
    }
    uint y10 = uint(clamp(round(64.0f + 876.0f * y), 64.0f, 940.0f));
    return float(y10 << 6u) / 65535.0f;
}

inline float2 pack_chroma(float cb, float cr, int bit_depth_8) {
    if (bit_depth_8 != 0) {
        float cb8 = clamp(round(128.0f + 224.0f * cb), 16.0f, 240.0f) / 255.0f;
        float cr8 = clamp(round(128.0f + 224.0f * cr), 16.0f, 240.0f) / 255.0f;
        return float2(cb8, cr8);
    }
    uint cb10 = uint(clamp(round(512.0f + 896.0f * cb), 64.0f, 960.0f));
    uint cr10 = uint(clamp(round(512.0f + 896.0f * cr), 64.0f, 960.0f));
    return float2(float(cb10 << 6u) / 65535.0f, float(cr10 << 6u) / 65535.0f);
}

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

    yTex.write(float4(pack_luma(ycc00.x, p.bit_depth_8), 0.0f, 0.0f, 1.0f), uint2(x0, y0));
    yTex.write(float4(pack_luma(ycc10.x, p.bit_depth_8), 0.0f, 0.0f, 1.0f), uint2(x0 + 1u, y0));

    float2 cbcr;
    if (p.chroma_sub_y == 2u) {
        uint y1 = min(y0 + 1u, p.dst_h - 1u);
        float3 rgb01 = apply_output_encoding(reconstruct_hdr_linear(srcBuf, illumMap, p, x0, y1), p, x0, y1, false);
        float3 rgb11 = apply_output_encoding(reconstruct_hdr_linear(srcBuf, illumMap, p, min(x0 + 1u, p.dst_w - 1u), y1), p, x0 + 1u, y1, false);
        float3 ycc01 = rgb_to_ycbcr(rgb01, use_bt2020);
        float3 ycc11 = rgb_to_ycbcr(rgb11, use_bt2020);
        yTex.write(float4(pack_luma(ycc01.x, p.bit_depth_8), 0.0f, 0.0f, 1.0f), uint2(x0, y1));
        yTex.write(float4(pack_luma(ycc11.x, p.bit_depth_8), 0.0f, 0.0f, 1.0f), uint2(x0 + 1u, y1));
        cbcr = 0.25f * (ycc00.yz + ycc10.yz + ycc01.yz + ycc11.yz);
    } else {
        cbcr = 0.5f * (ycc00.yz + ycc10.yz);
    }

    float2 packed_uv = pack_chroma(cbcr.x, cbcr.y, p.bit_depth_8);
    uvTex.write(float4(packed_uv.x, packed_uv.y, 0.0f, 1.0f), cid);
}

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
