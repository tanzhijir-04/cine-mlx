#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>

#include <mlx/mlx.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "cine_native.h"

namespace mx = mlx::core;

namespace {

// Must match structs in cine_kernels.metal
struct ExtractParams {
    uint32_t width;
    uint32_t height;
    uint32_t batch_offset_elems;
};

struct PyrSizeParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
};

struct FlowLevelParams {
    uint32_t w;
    uint32_t h;
    uint32_t prev_w;
    uint32_t prev_h;
    int32_t has_prev;
};

struct VfiWarpParams {
    uint32_t width;
    uint32_t height;
    float t;
    uint32_t out_offset;
};

struct IllumParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t illum_w;
    uint32_t illum_h;
    uint32_t batch_offset_elems;
};

struct FusedPostParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t illum_w;
    uint32_t illum_h;
    uint32_t batch_offset_elems;
    int32_t color_space;
    float itm_strength;
    float ema_hi;
    float grain;
    float fast_detail;
    uint32_t frame_seed;
    uint32_t chroma_sub_y;
    int32_t view_mode;
    int32_t use_ai_gainmap;
    float ai_log2_peak;
    int32_t bit_depth_8;
};

// ============================================================================
// Unified Native C++ MLX Super-Resolution Engine
// Supports BOTH:
//   1. SRVGGNetCompact (Real-ESRGAN-general-x4v3 & WDN denoise)
//   2. RRDBNet (Real-ESRGAN-x4plus 23-block & Real-ESRGAN-anime-6B 6-block!)
// ============================================================================
struct RDBWeights {
    std::vector<mx::array> w; // 5 conv weights
    std::vector<mx::array> b; // 5 conv biases
};

struct RRDBWeights {
    RDBWeights rdb[3];
};

static mx::array nearest_upsample_2x(const mx::array& x) {
    // x: [B, H, W, C] -> [B, H*2, W*2, C]
    int B = x.shape(0), H = x.shape(1), W = x.shape(2), C = x.shape(3);
    mx::array r = mx::reshape(x, {B, H, 1, W, 1, C});
    r = mx::broadcast_to(r, {B, H, 2, W, 2, C});
    return mx::reshape(r, {B, H * 2, W * 2, C});
}

static mx::array leaky_relu_fp16(const mx::array& x, float neg_slope = 0.2f) {
    mx::array zero = mx::array(0.0f, mx::float16);
    mx::array slope = mx::array(neg_slope, mx::float16);
    return mx::maximum(x, zero) + slope * mx::minimum(x, zero);
}

struct UnifiedMlxVSR {
    enum class Kind { None, SRVGGCompact, RRDBNet };
    Kind kind = Kind::None;
    int upscale = 4;
    int num_blocks = 0;
    std::string loaded_path;
    std::string display_name = "metal-catmull-rom";

    // Compiled single-tile/batch forward function
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_fn;

    bool load(const std::string& weights_path) {
        if (weights_path.empty()) return false;
        if (kind != Kind::None && loaded_path == weights_path) return true;

        std::ifstream f(weights_path);
        if (!f.good()) return false;
        f.close();

        try {
            auto [raw, meta] = mx::load_safetensors(weights_path);
            if (raw.empty()) return false;

            // Detect RRDBNet (Real-ESRGAN-x4plus / anime-6B)
            if (raw.count("conv_first.weight") && raw.count("conv_last.weight") && raw.count("conv_up1.weight")) {
                return load_rrdb(raw, weights_path);
            }
            // Otherwise try SRVGGNetCompact (Real-ESRGAN-general-x4v3 / wdn)
            return load_srvgg(raw, weights_path);
        } catch (...) {
            kind = Kind::None;
            loaded_path.clear();
            return false;
        }
    }

    static mx::array to_ohwi_fp16(const mx::array& w, bool is_oihw) {
        mx::array t = is_oihw ? mx::transpose(w, {0, 2, 3, 1}) : w;
        return mx::astype(t, mx::float16);
    }

    bool load_rrdb(const std::unordered_map<std::string, mx::array>& raw, const std::string& path) {
        const auto& cf = raw.at("conv_first.weight");
        bool is_oihw = (cf.shape(1) == 3 && cf.shape(3) != 3);

        std::set<int> block_ids;
        for (const auto& [k, _] : raw) {
            if (k.rfind("body.", 0) == 0) {
                size_t dot = k.find('.', 5);
                if (dot != std::string::npos) {
                    std::string id_s = k.substr(5, dot - 5);
                    if (!id_s.empty() && std::all_of(id_s.begin(), id_s.end(), ::isdigit)) {
                        block_ids.insert(std::stoi(id_s));
                    }
                }
            }
        }
        if (block_ids.empty()) return false;

        auto conv_first_w = to_ohwi_fp16(raw.at("conv_first.weight"), is_oihw);
        auto conv_first_b = mx::astype(raw.at("conv_first.bias"), mx::float16);
        auto conv_body_w  = to_ohwi_fp16(raw.at("conv_body.weight"), is_oihw);
        auto conv_body_b  = mx::astype(raw.at("conv_body.bias"), mx::float16);
        auto conv_up1_w   = to_ohwi_fp16(raw.at("conv_up1.weight"), is_oihw);
        auto conv_up1_b   = mx::astype(raw.at("conv_up1.bias"), mx::float16);
        auto conv_up2_w   = to_ohwi_fp16(raw.at("conv_up2.weight"), is_oihw);
        auto conv_up2_b   = mx::astype(raw.at("conv_up2.bias"), mx::float16);
        auto conv_hr_w    = to_ohwi_fp16(raw.at("conv_hr.weight"), is_oihw);
        auto conv_hr_b    = mx::astype(raw.at("conv_hr.bias"), mx::float16);
        auto conv_last_w  = to_ohwi_fp16(raw.at("conv_last.weight"), is_oihw);
        auto conv_last_b  = mx::astype(raw.at("conv_last.bias"), mx::float16);

        std::vector<RRDBWeights> blocks;
        blocks.reserve(block_ids.size());
        std::vector<mx::array> to_eval = {
            conv_first_w, conv_first_b, conv_body_w, conv_body_b,
            conv_up1_w, conv_up1_b, conv_up2_w, conv_up2_b,
            conv_hr_w, conv_hr_b, conv_last_w, conv_last_b
        };

        for (int bi : block_ids) {
            RRDBWeights rrdb;
            for (int r = 0; r < 3; ++r) {
                for (int c = 1; c <= 5; ++c) {
                    std::string pfx = "body." + std::to_string(bi) + ".rdb" + std::to_string(r + 1) + ".conv" + std::to_string(c);
                    auto w = to_ohwi_fp16(raw.at(pfx + ".weight"), is_oihw);
                    auto b = mx::astype(raw.at(pfx + ".bias"), mx::float16);
                    to_eval.push_back(w);
                    to_eval.push_back(b);
                    rrdb.rdb[r].w.push_back(std::move(w));
                    rrdb.rdb[r].b.push_back(std::move(b));
                }
            }
            blocks.push_back(std::move(rrdb));
        }
        mx::eval(to_eval);

        num_blocks = int(blocks.size());
        upscale = 4;
        kind = Kind::RRDBNet;
        loaded_path = path;
        display_name = "realesrgan-rrdb-" + std::to_string(num_blocks) + "B-mlx";

        auto shared_blocks = std::make_shared<std::vector<RRDBWeights>>(std::move(blocks));
        // Note: For 23-block RRDBNet (345 conv layers), uncompiled lazy Metal execution or
        // block-level execution avoids huge compile graph startup time while running 100% on Metal GPU!
        compiled_fn = [shared_blocks, conv_first_w, conv_first_b, conv_body_w, conv_body_b,
                       conv_up1_w, conv_up1_b, conv_up2_w, conv_up2_b,
                       conv_hr_w, conv_hr_b, conv_last_w, conv_last_b](
                          const std::vector<mx::array>& inputs) -> std::vector<mx::array> {
            mx::array x = inputs[0];
            mx::array scale_02 = mx::array(0.2f, mx::float16);
            mx::array zero = mx::array(0.0f, mx::float16);
            mx::array one = mx::array(1.0f, mx::float16);

            mx::array feat = mx::conv2d(x, conv_first_w, {1, 1}, {1, 1}) + conv_first_b;
            mx::array trunk = feat;

            int bi = 0;
            for (const auto& rrdb : *shared_blocks) {
                mx::array h = trunk;
                for (int r = 0; r < 3; ++r) {
                    const auto& rdb = rrdb.rdb[r];
                    mx::array x1 = leaky_relu_fp16(mx::conv2d(h, rdb.w[0], {1, 1}, {1, 1}) + rdb.b[0]);
                    mx::array x2 = leaky_relu_fp16(mx::conv2d(mx::concatenate({h, x1}, -1), rdb.w[1], {1, 1}, {1, 1}) + rdb.b[1]);
                    mx::array x3 = leaky_relu_fp16(mx::conv2d(mx::concatenate({h, x1, x2}, -1), rdb.w[2], {1, 1}, {1, 1}) + rdb.b[2]);
                    mx::array x4 = leaky_relu_fp16(mx::conv2d(mx::concatenate({h, x1, x2, x3}, -1), rdb.w[3], {1, 1}, {1, 1}) + rdb.b[3]);
                    mx::array x5 = mx::conv2d(mx::concatenate({h, x1, x2, x3, x4}, -1), rdb.w[4], {1, 1}, {1, 1}) + rdb.b[4];
                    h = h + x5 * scale_02;
                }
                trunk = trunk + h * scale_02;
                // Periodic eval every 6 RRDB blocks keeps peak graph memory tight on 32GB Mac
                if ((++bi % 6) == 0) {
                    mx::eval(trunk);
                }
            }

            trunk = mx::conv2d(trunk, conv_body_w, {1, 1}, {1, 1}) + conv_body_b;
            feat = feat + trunk;
            feat = leaky_relu_fp16(mx::conv2d(nearest_upsample_2x(feat), conv_up1_w, {1, 1}, {1, 1}) + conv_up1_b);
            feat = leaky_relu_fp16(mx::conv2d(nearest_upsample_2x(feat), conv_up2_w, {1, 1}, {1, 1}) + conv_up2_b);
            feat = leaky_relu_fp16(mx::conv2d(feat, conv_hr_w, {1, 1}, {1, 1}) + conv_hr_b);
            mx::array out = mx::clip(mx::conv2d(feat, conv_last_w, {1, 1}, {1, 1}) + conv_last_b, zero, one);
            return {out};
        };
        return true;
    }

    bool load_srvgg(const std::unordered_map<std::string, mx::array>& raw, const std::string& path) {
        std::set<int> conv_indices;
        std::string prefix;
        for (const auto& [k, v] : raw) {
            for (const char* cand : {"body.", "convs."}) {
                std::string cs(cand);
                if (k.rfind(cs, 0) == 0 && k.size() > cs.size() + 7 &&
                    k.compare(k.size() - 7, 7, ".weight") == 0 && v.ndim() == 4) {
                    std::string mid = k.substr(cs.size(), k.size() - cs.size() - 7);
                    if (!mid.empty() && std::all_of(mid.begin(), mid.end(), ::isdigit)) {
                        conv_indices.insert(std::stoi(mid));
                        prefix = cs;
                    }
                }
            }
        }
        if (conv_indices.size() < 3) return false;

        std::vector<int> sorted_idx(conv_indices.begin(), conv_indices.end());
        const auto& first_w = raw.at(prefix + std::to_string(sorted_idx.front()) + ".weight");
        const auto& last_w = raw.at(prefix + std::to_string(sorted_idx.back()) + ".weight");

        bool is_oihw = false;
        if (first_w.shape(1) == 3 && first_w.shape(2) == 3 && first_w.shape(3) == 3) {
            const auto& sec_w = raw.at(prefix + std::to_string(sorted_idx[1]) + ".weight");
            is_oihw = (sec_w.shape(2) == 3 && sec_w.shape(3) == 3 && sec_w.shape(1) > 3);
        } else {
            is_oihw = (first_w.shape(1) == 3 && first_w.shape(3) != 3);
        }

        upscale = int(std::round(std::sqrt(double(last_w.shape(0)) / 3.0)));
        if (upscale != 2 && upscale != 4) return false;

        std::vector<mx::array> conv_w, conv_b, prelu_a;
        for (size_t i = 0; i < sorted_idx.size(); ++i) {
            int bi = sorted_idx[i];
            conv_w.push_back(to_ohwi_fp16(raw.at(prefix + std::to_string(bi) + ".weight"), is_oihw));
            std::string bk = prefix + std::to_string(bi) + ".bias";
            conv_b.push_back(raw.count(bk) ? mx::astype(raw.at(bk), mx::float16)
                                           : mx::zeros({conv_w.back().shape(0)}, mx::float16));
            if (i + 1 < sorted_idx.size()) {
                std::string pk = prefix + std::to_string(bi + 1) + ".weight";
                prelu_a.push_back(raw.count(pk) ? mx::astype(raw.at(pk), mx::float16)
                                                : mx::full({conv_w.back().shape(0)}, 0.25f, mx::float16));
            }
        }
        mx::eval(conv_w);
        mx::eval(conv_b);
        mx::eval(prelu_a);

        int r = upscale;
        kind = Kind::SRVGGCompact;
        num_blocks = int(conv_w.size());
        loaded_path = path;
        display_name = "realesrgan-x" + std::to_string(upscale) + "-compact-mlx";

        compiled_fn = mx::compile(
            [conv_w, conv_b, prelu_a, r](const std::vector<mx::array>& inputs) -> std::vector<mx::array> {
                mx::array x = inputs[0];
                mx::array out = x;
                mx::array zero = mx::array(0.0f, mx::float16);
                mx::array one = mx::array(1.0f, mx::float16);

                for (size_t i = 0; i + 1 < conv_w.size(); ++i) {
                    out = mx::conv2d(out, conv_w[i], {1, 1}, {1, 1}) + conv_b[i];
                    out = mx::maximum(out, zero) + prelu_a[i] * mx::minimum(out, zero);
                }
                out = mx::conv2d(out, conv_w.back(), {1, 1}, {1, 1}) + conv_b.back();

                int B = out.shape(0), H = out.shape(1), W = out.shape(2);
                out = mx::reshape(out, {B, H, W, 3, r, r});
                out = mx::transpose(out, {0, 1, 4, 2, 5, 3});
                out = mx::reshape(out, {B, H * r, W * r, 3});

                mx::array base = mx::reshape(x, {B, H, 1, W, 1, 3});
                base = mx::broadcast_to(base, {B, H, r, W, r, 3});
                base = mx::reshape(base, {B, H * r, W * r, 3});

                return {mx::clip(out + base, zero, one)};
            },
            /*shapeless=*/false
        );
        return true;
    }

    mx::array forward_batch(const mx::array& batch_fp16, int requested_tile) {
        int B = batch_fp16.shape(0);
        int H = batch_fp16.shape(1);
        int W = batch_fp16.shape(2);

        // RRDBNet 23-block uses deeper intermediate feature maps -> cap tile size safely
        int tile_size = (kind == Kind::RRDBNet && num_blocks >= 12)
            ? std::min(requested_tile, 320)
            : requested_tile;

        if (H <= tile_size && W <= tile_size) {
            return compiled_fn({batch_fp16})[0];
        }

        int overlap = 20;
        int step = std::max(64, tile_size - overlap * 2);
        int out_h = H * upscale;
        int out_w = W * upscale;

        std::vector<int> ys, xs;
        for (int y = 0; y < H; y += step) {
            ys.push_back(std::min(y, std::max(0, H - tile_size)));
            if (ys.back() + tile_size >= H) break;
        }
        for (int x = 0; x < W; x += step) {
            xs.push_back(std::min(x, std::max(0, W - tile_size)));
            if (xs.back() + tile_size >= W) break;
        }

        mx::array full_out = mx::zeros({B, out_h, out_w, 3}, mx::float32);
        mx::array full_w = mx::zeros({1, out_h, out_w, 1}, mx::float32);
        mx::eval(full_out, full_w);
        float* dst_p = full_out.data<float>();
        float* dst_w = full_w.data<float>();

        for (int y0 : ys) {
            int y1 = std::min(H, y0 + tile_size);
            for (int x0 : xs) {
                int x1 = std::min(W, x0 + tile_size);
                mx::array tile = mx::slice(batch_fp16, {0, y0, x0, 0}, {B, y1, x1, 3});
                mx::array pred = mx::astype(compiled_fn({tile})[0], mx::float32);
                mx::eval(pred);

                int th = pred.shape(1), tw = pred.shape(2);
                const float* src_p = pred.data<float>();
                int oy0 = y0 * upscale, ox0 = x0 * upscale;
                int ov = overlap * upscale;

                for (int ty = 0; ty < th; ++ty) {
                    float fy = 1.0f;
                    if (y0 > 0 && ty < ov) fy = 0.05f + 0.95f * float(ty) / float(ov);
                    if (y1 < H && ty >= th - ov) fy = std::min(fy, 0.05f + 0.95f * float(th - 1 - ty) / float(ov));
                    for (int tx = 0; tx < tw; ++tx) {
                        float fx = 1.0f;
                        if (x0 > 0 && tx < ov) fx = 0.05f + 0.95f * float(tx) / float(ov);
                        if (x1 < W && tx >= tw - ov) fx = std::min(fx, 0.05f + 0.95f * float(tw - 1 - tx) / float(ov));
                        float m = fx * fy;
                        dst_w[(oy0 + ty) * out_w + (ox0 + tx)] += m;
                        for (int b = 0; b < B; ++b) {
                            size_t si = ((size_t(b) * th + ty) * tw + tx) * 3;
                            size_t di = ((size_t(b) * out_h + (oy0 + ty)) * out_w + (ox0 + tx)) * 3;
                            dst_p[di + 0] += src_p[si + 0] * m;
                            dst_p[di + 1] += src_p[si + 1] * m;
                            dst_p[di + 2] += src_p[si + 2] * m;
                        }
                    }
                }
            }
        }
        return mx::astype(mx::clip(full_out / mx::maximum(full_w, mx::array(1e-6f)), mx::array(0.0f), mx::array(1.0f)), mx::float16);
    }
};

// ============================================================================
// Native C++ MLX Neural Inverse Tone Mapping Engine: GMNet (ICLR 2025, BF16)
// Dual-branch Global Luminance Estimation + Local Contrast Restoration
// Predicts physical HDR Gain Map (Linear_HDR = Linear_SDR * 2^(qgm * log2(peak)))
// Uses native bfloat16 (FP32 exponent range -> zero overflow, half VRAM!)
// ============================================================================
static mx::array relu_bf16(const mx::array& x) {
    return mx::maximum(x, mx::array(0.0f, mx::bfloat16));
}

static mx::array adaptive_avg_pool2d_3x3(const mx::array& x) {
    int B = x.shape(0), H = x.shape(1), W = x.shape(2), C = x.shape(3);
    std::vector<mx::array> rows;
    rows.reserve(3);
    for (int i = 0; i < 3; ++i) {
        int h0 = (i * H) / 3;
        int h1 = (int)std::ceil(double((i + 1) * H) / 3.0);
        std::vector<mx::array> cols;
        cols.reserve(3);
        for (int j = 0; j < 3; ++j) {
            int w0 = (j * W) / 3;
            int w1 = (int)std::ceil(double((j + 1) * W) / 3.0);
            mx::array patch = mx::slice(x, {0, h0, w0, 0}, {B, h1, w1, C});
            cols.push_back(mx::mean(patch, {1, 2}, /*keepdims=*/true));
        }
        rows.push_back(mx::concatenate(cols, 2));
    }
    return mx::concatenate(rows, 1);
}

static mx::array pixel_shuffle_2x_nhwc(const mx::array& x) {
    int B = x.shape(0), H = x.shape(1), W = x.shape(2), C4 = x.shape(3);
    int C = C4 / 4;
    mx::array r = mx::reshape(x, {B, H, W, C, 2, 2});
    r = mx::transpose(r, {0, 1, 4, 2, 5, 3});
    return mx::reshape(r, {B, H * 2, W * 2, C});
}

static void resize_fp16_rgb_to_f32(
    const __fp16* src, uint32_t srcW, uint32_t srcH,
    float* dst, uint32_t dstW, uint32_t dstH
) {
    float sx = float(srcW) / float(dstW);
    float sy = float(srcH) / float(dstH);
    for (uint32_t y = 0; y < dstH; ++y) {
        float fy = std::clamp((float(y) + 0.5f) * sy - 0.5f, 0.0f, float(srcH - 1));
        uint32_t y0 = uint32_t(std::floor(fy));
        uint32_t y1 = std::min(y0 + 1u, srcH - 1u);
        float wy = fy - float(y0);
        for (uint32_t x = 0; x < dstW; ++x) {
            float fx = std::clamp((float(x) + 0.5f) * sx - 0.5f, 0.0f, float(srcW - 1));
            uint32_t x0 = uint32_t(std::floor(fx));
            uint32_t x1 = std::min(x0 + 1u, srcW - 1u);
            float wx = fx - float(x0);
            size_t i00 = (size_t(y0) * srcW + x0) * 3;
            size_t i10 = (size_t(y0) * srcW + x1) * 3;
            size_t i01 = (size_t(y1) * srcW + x0) * 3;
            size_t i11 = (size_t(y1) * srcW + x1) * 3;
            size_t di = (size_t(y) * dstW + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float a = float(src[i00 + c]) * (1.0f - wx) + float(src[i10 + c]) * wx;
                float b = float(src[i01 + c]) * (1.0f - wx) + float(src[i11 + c]) * wx;
                dst[di + c] = std::clamp(a * (1.0f - wy) + b * wy, 0.0f, 1.0f);
            }
        }
    }
}

struct UnifiedMlxGMNet {
    bool loaded = false;
    std::string loaded_path;
    std::string display_name = "gmnet-bf16-mlx";
    std::unordered_map<std::string, mx::array> w;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_fn;

    bool load(const std::string& weights_path) {
        if (weights_path.empty()) return false;
        if (loaded && loaded_path == weights_path) return true;

        std::ifstream f(weights_path);
        if (!f.good()) return false;
        f.close();

        try {
            auto [raw, meta] = mx::load_safetensors(weights_path);
            if (!raw.count("down1.conv.0.weight") || !raw.count("conv_last.weight")) {
                return false;
            }
            std::unordered_map<std::string, mx::array> bf;
            std::vector<mx::array> to_eval;
            to_eval.reserve(raw.size());
            for (const auto& [k, v] : raw) {
                mx::array a = mx::astype(v, mx::bfloat16);
                to_eval.push_back(a);
                bf.emplace(k, std::move(a));
            }
            mx::eval(to_eval);
            w = std::move(bf);
            loaded = true;
            loaded_path = weights_path;
            display_name = (weights_path.find("cinema") != std::string::npos ||
                            weights_path.find("synthetic") != std::string::npos)
                ? "gmnet-cinema-bf16-mlx"
                : "gmnet-realworld-bf16-mlx";

            auto weights_ptr = std::make_shared<std::unordered_map<std::string, mx::array>>(w);
            compiled_fn = mx::compile(
                [weights_ptr](const std::vector<mx::array>& inputs) -> std::vector<mx::array> {
                    const auto& wt = *weights_ptr;
                    auto conv = [&](const mx::array& x, const std::string& pfx, int stride = 1, int pad = 1) -> mx::array {
                        mx::array y = mx::conv2d(x, wt.at(pfx + ".weight"), {stride, stride}, {pad, pad});
                        auto it = wt.find(pfx + ".bias");
                        if (it != wt.end()) y = y + it->second;
                        return y;
                    };
                    auto down_conv = [&](mx::array x, const std::string& pfx) -> mx::array {
                        x = relu_bf16(conv(x, pfx + ".conv.0", 2, 1));
                        x = relu_bf16(conv(x, pfx + ".conv.2", 1, 1));
                        x = relu_bf16(conv(x, pfx + ".conv.4", 1, 1));
                        return x;
                    };
                    auto res_layer = [&](mx::array x, const std::string& pfx, int cnt) -> mx::array {
                        for (int i = 0; i < cnt; ++i) {
                            std::string bp = pfx + "." + std::to_string(i);
                            mx::array o = relu_bf16(conv(x, bp + ".conv1", 1, 1));
                            o = conv(o, bp + ".conv2", 1, 1);
                            x = x + o;
                        }
                        return x;
                    };
                    auto sq_module = [&](mx::array x, const std::string& pfx, int sz) -> mx::array {
                        if (sz == 1) {
                            x = mx::mean(x, {1, 2}, /*keepdims=*/true);
                        } else {
                            x = adaptive_avg_pool2d_3x3(x);
                        }
                        x = relu_bf16(conv(x, pfx + ".conv.0", 1, 0));
                        x = relu_bf16(conv(x, pfx + ".conv.2", 1, 0));
                        x = conv(x, pfx + ".conv.4", 1, 0);
                        return x;
                    };

                    mx::array x_lq = inputs[0];
                    mx::array x_thumb = inputs[1];

                    // Global branch (256x256 thumbnail)
                    mx::array y = down_conv(x_thumb, "down1");
                    y = down_conv(y, "down2");
                    y = res_layer(y, "res_y", 5);

                    mx::array kernel = sq_module(y, "sq_ker", 3);   // (1, 3, 3, 64)
                    mx::array cse    = sq_module(y, "sq_chn", 1);   // (1, 1, 1, 64)
                    mx::array qmax   = sq_module(y, "sq_qmax", 1);  // (1, 1, 1, 1)

                    // Local branch
                    mx::array x = down_conv(x_lq, "down_x");
                    x = res_layer(x, "res1", 5);

                    // Dynamic depthwise 3x3 conv predicted by global branch
                    int C = x.shape(3);
                    mx::array k0 = mx::reshape(kernel, {3, 3, C});
                    mx::array w_dw = mx::reshape(mx::transpose(k0, {2, 0, 1}), {C, 3, 3, 1});
                    mx::array mask = mx::conv2d(x, w_dw, {1, 1}, {1, 1}, {1, 1}, C);
                    mask = relu_bf16(conv(mask, "mask_est.0", 1, 1));
                    mask = mx::sigmoid(conv(mask, "mask_est.2", 1, 1));
                    x = x * mask;

                    x = res_layer(x, "res2", 5);
                    x = x * mx::sigmoid(cse);

                    x = res_layer(x, "res3", 5);
                    mx::array out = relu_bf16(pixel_shuffle_2x_nhwc(conv(x, "upconv", 1, 1)));
                    out = conv(relu_bf16(conv(out, "HRconv", 1, 1)), "conv_last", 1, 1);
                    mx::array qgm = mx::clip(qmax * out, mx::array(0.0f, mx::bfloat16), mx::array(1.0f, mx::bfloat16));
                    return {mx::astype(qgm, mx::float32)};
                },
                /*shapeless=*/false
            );
            return true;
        } catch (...) {
            loaded = false;
            loaded_path.clear();
            w.clear();
            return false;
        }
    }

    // Run GMNet on one FP16 RGB frame -> writes float32 Gain Map [0..1] into outGainMap (outW x outH)
    // Returns peak predicted Gain Map value in [0..1]
    float infer_frame(
        const __fp16* srcFp16, uint32_t srcW, uint32_t srcH,
        int itm_mode,
        std::vector<float>& outGainMap, uint32_t& outW, uint32_t& outH
    ) {
        // Choose Gain Map inference resolution:
        // mode 1 (fast): 1/4 scale (capped to max width 640, min 240 -> ~18-25 fps on 1080p, ~5-8 fps on 4K!)
        // mode 2 (fine): 1/2 scale (capped to max width 960, min 320 -> crispest local detail)
        uint32_t div = (itm_mode >= 2) ? 2u : 4u;
        uint32_t maxW = (itm_mode >= 2) ? 960u : 640u;
        uint32_t minW = (itm_mode >= 2) ? 320u : 240u;

        uint32_t lw = std::max(minW, std::min(maxW, srcW / div));
        lw = std::min(lw, srcW);
        uint32_t lh = std::max(16u, uint32_t(std::round(double(lw) * double(srcH) / double(std::max(1u, srcW)))));
        lw = std::max(16u, lw & ~1u);
        lh = std::max(16u, lh & ~1u);

        std::vector<float> thumbBuf(256u * 256u * 3u);
        std::vector<float> lqBuf(size_t(lw) * size_t(lh) * 3u);
        resize_fp16_rgb_to_f32(srcFp16, srcW, srcH, thumbBuf.data(), 256, 256);
        resize_fp16_rgb_to_f32(srcFp16, srcW, srcH, lqBuf.data(), lw, lh);

        mx::array x_lq = mx::astype(mx::array(lqBuf.data(), {1, int(lh), int(lw), 3}, mx::float32), mx::bfloat16);
        mx::array x_th = mx::astype(mx::array(thumbBuf.data(), {1, 256, 256, 3}, mx::float32), mx::bfloat16);

        mx::array qgm = compiled_fn({x_lq, x_th})[0];
        mx::eval(qgm);

        outH = uint32_t(qgm.shape(1));
        outW = uint32_t(qgm.shape(2));
        size_t n = size_t(outW) * size_t(outH);
        outGainMap.resize(n);
        const float* p = qgm.data<float>();
        float maxV = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float v = std::isfinite(p[i]) ? std::clamp(p[i], 0.0f, 1.0f) : 0.0f;
            outGainMap[i] = v;
            if (v > maxV) maxV = v;
        }
        return maxV;
    }
};

// Shared cached Metal runtime & VSR/ITM models (instant slider updates in live preview!)
struct MetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> psoExtract = nil;
    id<MTLComputePipelineState> psoRgbToLuma = nil;
    id<MTLComputePipelineState> psoDown2x = nil;
    id<MTLComputePipelineState> psoLkLevel = nil;
    id<MTLComputePipelineState> psoSmoothFlow = nil;
    id<MTLComputePipelineState> psoWarpBlend = nil;
    id<MTLComputePipelineState> psoIllum = nil;
    id<MTLComputePipelineState> psoFusedExport = nil;
    id<MTLComputePipelineState> psoFusedPreview = nil;
    std::string loadedShaderPath;

    bool ensure(const char* shader_path, std::string& err) {
        if (device && loadedShaderPath == shader_path) return true;
        device = MTLCreateSystemDefaultDevice();
        if (!device) { err = "No Metal GPU device available"; return false; }
        queue = [device newCommandQueue];

        NSError* nsErr = nil;
        NSString* sp = [NSString stringWithUTF8String:shader_path];
        NSString* src = [NSString stringWithContentsOfFile:sp encoding:NSUTF8StringEncoding error:&nsErr];
        if (!src) {
            err = std::string("Failed to read Metal shader: ") + (nsErr ? nsErr.localizedDescription.UTF8String : "unknown");
            return false;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&nsErr];
        if (!lib) {
            err = std::string("Metal shader compile failed: ") + (nsErr ? nsErr.localizedDescription.UTF8String : "unknown");
            return false;
        }
        auto makePSO = [&](NSString* n) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:n];
            return fn ? [device newComputePipelineStateWithFunction:fn error:&nsErr] : nil;
        };
        psoExtract = makePSO(@"bgra_tex_to_fp16_rgb");
        psoRgbToLuma = makePSO(@"vfi_rgb_to_luma");
        psoDown2x = makePSO(@"vfi_downsample_2x");
        psoLkLevel = makePSO(@"vfi_lk_level");
        psoSmoothFlow = makePSO(@"vfi_smooth_flow");
        psoWarpBlend = makePSO(@"vfi_warp_blend");
        psoIllum = makePSO(@"itm_build_illum_map");
        psoFusedExport = makePSO(@"fused_resize_itm_log_yuv10");
        psoFusedPreview = makePSO(@"fused_preview_rgba8");
        if (!psoExtract || !psoRgbToLuma || !psoDown2x || !psoLkLevel || !psoSmoothFlow || !psoWarpBlend ||
            !psoIllum || !psoFusedExport || !psoFusedPreview) {
            err = "Failed to build Metal compute pipelines";
            return false;
        }
        loadedShaderPath = shader_path;
        return true;
    }
};

// Reusable 4-Level Pyramid Optical Flow workspace (allocates once per video!)
struct PyramidVfiContext {
    static constexpr int LEVELS = 4;
    uint32_t lw[LEVELS]{}, lh[LEVELS]{};
    id<MTLBuffer> luma0[LEVELS]{};
    id<MTLBuffer> luma1[LEVELS]{};
    id<MTLBuffer> flow01[LEVELS]{};
    id<MTLBuffer> flow10[LEVELS]{};
    id<MTLBuffer> flowTmp[LEVELS]{};

    void init(id<MTLDevice> dev, uint32_t w, uint32_t h) {
        uint32_t cw = w, ch = h;
        for (int i = 0; i < LEVELS; ++i) {
            lw[i] = cw; lh[i] = ch;
            size_t n = size_t(cw) * size_t(ch);
            luma0[i]   = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModePrivate];
            luma1[i]   = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModePrivate];
            flow01[i]  = [dev newBufferWithLength:n * sizeof(float) * 2 options:MTLResourceStorageModePrivate];
            flow10[i]  = [dev newBufferWithLength:n * sizeof(float) * 2 options:MTLResourceStorageModePrivate];
            flowTmp[i] = [dev newBufferWithLength:n * sizeof(float) * 2 options:MTLResourceStorageModePrivate];
            cw = std::max(16u, (cw + 1u) / 2u);
            ch = std::max(16u, (ch + 1u) / 2u);
        }
    }

    // Compute bidirectional 4-level pyramid optical flow once per input frame pair!
    void compute_bidirectional_flow(id<MTLCommandQueue> queue, const MetalRuntime& rt, id<MTLBuffer> f0, id<MTLBuffer> f1) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize tg = MTLSizeMake(16, 16, 1);

        auto gridFor = [](uint32_t w, uint32_t h) { return MTLSizeMake((w + 15) / 16, (h + 15) / 16, 1); };

        // 1. Extract L0 luma for both frames
        [enc setComputePipelineState:rt.psoRgbToLuma];
        PyrSizeParams sp0{lw[0], lh[0], lw[0], lh[0]};
        [enc setBytes:&sp0 length:sizeof(sp0) atIndex:2];
        [enc setBuffer:f0 offset:0 atIndex:0];
        [enc setBuffer:luma0[0] offset:0 atIndex:1];
        [enc dispatchThreadgroups:gridFor(lw[0], lh[0]) threadsPerThreadgroup:tg];
        [enc setBuffer:f1 offset:0 atIndex:0];
        [enc setBuffer:luma1[0] offset:0 atIndex:1];
        [enc dispatchThreadgroups:gridFor(lw[0], lh[0]) threadsPerThreadgroup:tg];

        // 2. Build L1..L3 downsampled Gaussian pyramids
        [enc setComputePipelineState:rt.psoDown2x];
        for (int i = 1; i < LEVELS; ++i) {
            PyrSizeParams dp{lw[i - 1], lh[i - 1], lw[i], lh[i]};
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            [enc setBuffer:luma0[i - 1] offset:0 atIndex:0];
            [enc setBuffer:luma0[i] offset:0 atIndex:1];
            [enc dispatchThreadgroups:gridFor(lw[i], lh[i]) threadsPerThreadgroup:tg];
            [enc setBuffer:luma1[i - 1] offset:0 atIndex:0];
            [enc setBuffer:luma1[i] offset:0 atIndex:1];
            [enc dispatchThreadgroups:gridFor(lw[i], lh[i]) threadsPerThreadgroup:tg];
        }

        // 3. Coarse-to-fine LK solve + bilateral flow regularization for BOTH 0->1 and 1->0
        for (int i = LEVELS - 1; i >= 0; --i) {
            bool hasPrev = (i < LEVELS - 1);
            FlowLevelParams fp{lw[i], lh[i], hasPrev ? lw[i + 1] : lw[i], hasPrev ? lh[i + 1] : lh[i], hasPrev ? 1 : 0};
            PyrSizeParams sp{lw[i], lh[i], lw[i], lh[i]};
            MTLSize gr = gridFor(lw[i], lh[i]);

            // Forward flow 0 -> 1
            [enc setComputePipelineState:rt.psoLkLevel];
            [enc setBuffer:luma0[i] offset:0 atIndex:0];
            [enc setBuffer:luma1[i] offset:0 atIndex:1];
            [enc setBuffer:(hasPrev ? flow01[i + 1] : flow01[i]) offset:0 atIndex:2];
            [enc setBuffer:flowTmp[i] offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];

            [enc setComputePipelineState:rt.psoSmoothFlow];
            [enc setBuffer:flowTmp[i] offset:0 atIndex:0];
            [enc setBuffer:flow01[i] offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];

            // Backward flow 1 -> 0
            [enc setComputePipelineState:rt.psoLkLevel];
            [enc setBuffer:luma1[i] offset:0 atIndex:0];
            [enc setBuffer:luma0[i] offset:0 atIndex:1];
            [enc setBuffer:(hasPrev ? flow10[i + 1] : flow10[i]) offset:0 atIndex:2];
            [enc setBuffer:flowTmp[i] offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];

            [enc setComputePipelineState:rt.psoSmoothFlow];
            [enc setBuffer:flowTmp[i] offset:0 atIndex:0];
            [enc setBuffer:flow10[i] offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    void synthesize(id<MTLCommandQueue> queue, const MetalRuntime& rt,
                    id<MTLBuffer> f0, id<MTLBuffer> f1, float alpha, id<MTLBuffer> outBuf) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:rt.psoWarpBlend];
        [enc setBuffer:f0 offset:0 atIndex:0];
        [enc setBuffer:f1 offset:0 atIndex:1];
        [enc setBuffer:flow01[0] offset:0 atIndex:2];
        [enc setBuffer:flow10[0] offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        VfiWarpParams wp{lw[0], lh[0], alpha, 0};
        [enc setBytes:&wp length:sizeof(wp) atIndex:5];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize gr = MTLSizeMake((lw[0] + 15) / 16, (lh[0] + 15) / 16, 1);
        [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
};

struct PreviewCache {
    std::string key; // input_path | quantized time | enable_vsr | weights_path | itm_mode | itm_weights_path
    uint32_t src_w = 0, src_h = 0;
    uint32_t sr_w = 0, sr_h = 0;
    uint32_t illum_w = 0, illum_h = 0;
    float ema_hi = 0.85f;
    int32_t use_ai_gainmap = 0;
    float ai_peak_qgm = 0.0f;
    std::string vsr_used;
    std::string itm_used;
    id<MTLBuffer> beforeFp16 = nil;
    id<MTLBuffer> srFp16 = nil;
    id<MTLBuffer> illumBuf = nil;
};

std::mutex g_engine_mtx;
MetalRuntime g_metal;
UnifiedMlxVSR g_vsr;
UnifiedMlxGMNet g_gmnet;
PreviewCache g_preview_cache;

static bool detect_scene_cut_fp16(const __fp16* a, const __fp16* b, uint32_t w, uint32_t h) {
    double sum_diff = 0.0;
    uint32_t count = 0;
    uint32_t step_y = std::max(1u, h / 24u);
    uint32_t step_x = std::max(1u, w / 32u);
    for (uint32_t y = 0; y < h; y += step_y) {
        for (uint32_t x = 0; x < w; x += step_x) {
            size_t idx = (size_t(y) * w + x) * 3;
            sum_diff += std::fabs(double(a[idx]) - double(b[idx])) +
                        std::fabs(double(a[idx + 1]) - double(b[idx + 1])) +
                        std::fabs(double(a[idx + 2]) - double(b[idx + 2]));
            count += 3;
        }
    }
    return count > 0 && (sum_diff / double(count)) > 0.24;
}

static float estimate_highlight_anchor_fp16(const __fp16* f, uint32_t w, uint32_t h) {
    double hi_sum = 0.0;
    uint32_t hi_cnt = 0;
    uint32_t step_y = std::max(1u, h / 30u);
    uint32_t step_x = std::max(1u, w / 40u);
    for (uint32_t y = 0; y < h; y += step_y) {
        for (uint32_t x = 0; x < w; x += step_x) {
            size_t idx = (size_t(y) * w + x) * 3;
            float luma = 0.2126f * float(f[idx]) + 0.7152f * float(f[idx + 1]) + 0.0722f * float(f[idx + 2]);
            if (luma > 0.70f) {
                hi_sum += double(luma);
                hi_cnt++;
            }
        }
    }
    return hi_cnt > 4 ? float(hi_sum / double(hi_cnt)) : 0.85f;
}

struct WorkBatch {
    id<MTLBuffer> inBuf = nil;
    uint32_t count = 0;
    std::vector<CMTime> pts;
    std::vector<float> ema_hi;
    std::vector<uint32_t> frame_idx;
    std::vector<uint8_t> is_cut;
};

std::atomic<bool> g_cancel_requested{false};
std::atomic<bool> g_pause_requested{false};
std::atomic<bool> g_is_exporting{false};
std::atomic<uint32_t> g_frames_done{0};
std::atomic<uint32_t> g_frames_total{0};
std::atomic<double> g_current_fps{0.0};

} // namespace

// ============================================================================
// Public C ABI
// ============================================================================
extern "C" int32_t cine_native_get_info(const char* weights_path, CineNativeInfo* out_info) {
    if (!out_info) return -1;
    std::memset(out_info, 0, sizeof(*out_info));
    @autoreleasepool {
        std::snprintf(out_info->mlx_version, sizeof(out_info->mlx_version), "%s", mx::version());
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            out_info->metal_ok = 1;
            std::snprintf(out_info->gpu_name, sizeof(out_info->gpu_name), "%s", dev.name.UTF8String);
            out_info->unified_memory_gb = double(dev.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0);
        }
        if (weights_path && weights_path[0] != '\0') {
            std::ifstream f(weights_path);
            out_info->realesrgan_available = f.good() ? 1 : 0;
        }
    }
    return 0;
}

extern "C" int32_t cine_native_get_live_stats(CineLiveStats* out_stats) {
    if (!out_stats) return -1;
    std::memset(out_stats, 0, sizeof(*out_stats));
    @autoreleasepool {
        out_stats->mlx_active_mb = double(mx::get_active_memory()) / (1024.0 * 1024.0);
        out_stats->mlx_peak_mb = double(mx::get_peak_memory()) / (1024.0 * 1024.0);
        out_stats->mlx_cache_mb = double(mx::get_cache_memory()) / (1024.0 * 1024.0);
        out_stats->current_fps = g_current_fps.load();
        out_stats->frames_done = g_frames_done.load();
        out_stats->frames_total = g_frames_total.load();
        out_stats->is_exporting = g_is_exporting.load() ? 1 : 0;
        out_stats->is_paused = g_pause_requested.load() ? 1 : 0;
        std::snprintf(out_stats->mlx_version, sizeof(out_stats->mlx_version), "%s", mx::version());
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            std::snprintf(out_stats->gpu_name, sizeof(out_stats->gpu_name), "%s", dev.name.UTF8String);
            out_stats->gpu_working_set_gb = double(dev.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    return 0;
}

extern "C" void cine_native_request_cancel(void) {
    g_cancel_requested.store(true);
    g_pause_requested.store(false);
}

extern "C" void cine_native_set_paused(int32_t paused) {
    g_pause_requested.store(paused != 0);
}

extern "C" void cine_native_clear_cache(void) {
    std::lock_guard<std::mutex> lk(g_engine_mtx);
    g_preview_cache = PreviewCache{};
    mx::clear_cache();
    mx::reset_peak_memory();
}

extern "C" void cine_native_shutdown(void) {
    // Signal any running decode/export worker to stop immediately
    g_cancel_requested.store(true);
    g_pause_requested.store(false);

    // Wait briefly for active export to unwind so we can safely drop Metal/MLX state
    for (int i = 0; i < 40 && g_is_exporting.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }

    if (g_engine_mtx.try_lock()) {
        std::lock_guard<std::mutex> lk(g_engine_mtx, std::adopt_lock);
        @autoreleasepool {
            g_preview_cache = PreviewCache{};
            g_vsr = UnifiedMlxVSR{};
            g_gmnet = UnifiedMlxGMNet{};
            g_metal = MetalRuntime{};
            mx::clear_cache();
            mx::reset_peak_memory();
        }
    } else {
        mx::clear_cache();
    }
}

// ============================================================================
// REAL MLX VSR + 2-PASS SPATIAL SDR-TO-HDR LIVE PREVIEW RENDERER
// ============================================================================
extern "C" int32_t cine_native_render_preview(
    const CinePreviewParams* params,
    CinePreviewResult* out_result
) {
    if (!params || !out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));
    auto fail = [&](const std::string& msg) -> int32_t {
        std::snprintf(out_result->error_msg, sizeof(out_result->error_msg), "%s", msg.c_str());
        return -1;
    };

    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(g_engine_mtx);

    @autoreleasepool {
        std::string err;
        if (!g_metal.ensure(params->shader_path, err)) return fail(err);
        id<MTLDevice> device = g_metal.device;
        id<MTLCommandQueue> queue = g_metal.queue;

        std::string wpath = (params->enable_vsr && params->use_realesrgan && params->weights_path) ? params->weights_path : "";
        std::string itmPath = (params->enable_color && params->itm_mode > 0 && params->itm_weights_path) ? params->itm_weights_path : "";
        int effectiveItmMode = (params->enable_color && !itmPath.empty()) ? params->itm_mode : 0;
        int timeBucket = int(std::round(params->time_sec * 10.0));
        std::string cacheKey = std::string(params->input_path) + "|" + std::to_string(timeBucket)
            + "|vsr=" + std::to_string(params->enable_vsr ? 1 : 0) + "|" + wpath
            + "|itm=" + std::to_string(effectiveItmMode) + "|" + itmPath;

        bool cacheHit = (g_preview_cache.key == cacheKey && g_preview_cache.srFp16 != nil && g_preview_cache.beforeFp16 != nil);

        if (!cacheHit) {
            // Decode exact frame at time_sec via AVAssetImageGenerator
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:params->input_path]];
            AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
            AVAssetImageGenerator* gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
            gen.appliesPreferredTrackTransform = YES;
            gen.requestedTimeToleranceBefore = CMTimeMakeWithSeconds(0.08, 600);
            gen.requestedTimeToleranceAfter = CMTimeMakeWithSeconds(0.08, 600);

            NSError* nsErr = nil;
            CMTime reqTime = CMTimeMakeWithSeconds(std::max(0.0, params->time_sec), 600);
            CGImageRef cgImg = [gen copyCGImageAtTime:reqTime actualTime:nullptr error:&nsErr];
            if (!cgImg) {
                return fail(std::string("预览抽帧失败: ") + (nsErr ? nsErr.localizedDescription.UTF8String : "unknown"));
            }

            uint32_t srcW = uint32_t(CGImageGetWidth(cgImg));
            uint32_t srcH = uint32_t(CGImageGetHeight(cgImg));
            // Cap input frame width to 960px for responsive interactive neural preview (still 4x -> 3840px!)
            if (srcW > 960) {
                double sc = 960.0 / double(srcW);
                srcW = 960;
                srcH = std::max(2u, uint32_t(std::round(double(srcH) * sc)) & ~1u);
            }

            std::vector<uint8_t> rgba8(size_t(srcW) * size_t(srcH) * 4);
            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            CGContextRef cgCtx = CGBitmapContextCreate(
                rgba8.data(), srcW, srcH, 8, srcW * 4, cs,
                kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
            );
            CGContextSetInterpolationQuality(cgCtx, kCGInterpolationHigh);
            CGContextDrawImage(cgCtx, CGRectMake(0, 0, srcW, srcH), cgImg);
            CGContextRelease(cgCtx);
            CGColorSpaceRelease(cs);
            CGImageRelease(cgImg);

            // Convert RGBA8 -> Shared FP16 RGB buffer
            size_t inElems = size_t(srcW) * size_t(srcH) * 3;
            id<MTLBuffer> beforeBuf = [device newBufferWithLength:inElems * sizeof(__fp16)
                                                          options:MTLResourceStorageModeShared];
            __fp16* dst16 = static_cast<__fp16*>(beforeBuf.contents);
            for (size_t i = 0, n = size_t(srcW) * size_t(srcH); i < n; ++i) {
                dst16[i * 3 + 0] = __fp16(float(rgba8[i * 4 + 0]) * (1.0f / 255.0f));
                dst16[i * 3 + 1] = __fp16(float(rgba8[i * 4 + 1]) * (1.0f / 255.0f));
                dst16[i * 3 + 2] = __fp16(float(rgba8[i * 4 + 2]) * (1.0f / 255.0f));
            }

            float emaHi = estimate_highlight_anchor_fp16(dst16, srcW, srcH);

            // Run REAL MLX C++ Super-Resolution Model (ONLY when enable_vsr == 1!)
            uint32_t srW = srcW, srH = srcH;
            id<MTLBuffer> srBuf = beforeBuf;
            std::string usedName = params->enable_vsr ? "metal-catmull-rom-detail" : "passthrough (VSR off)";

            if (params->enable_vsr && !wpath.empty() && g_vsr.load(wpath)) {
                mx::array inArr(
                    beforeBuf.contents,
                    {1, int(srcH), int(srcW), 3},
                    mx::float16,
                    [](void*) {}
                );
                mx::array srOut = g_vsr.forward_batch(inArr, 480);
                mx::eval(srOut);
                srH = uint32_t(srOut.shape(1));
                srW = uint32_t(srOut.shape(2));
                size_t srBytes = srOut.nbytes();
                srBuf = [device newBufferWithLength:srBytes options:MTLResourceStorageModeShared];
                std::memcpy(srBuf.contents, srOut.data<void>(), srBytes);
                usedName = g_vsr.display_name;
            }

            // Build AI Neural HDR Gain Map (GMNet BF16) OR Metal Spatial Illumination Map
            uint32_t illumW = 0, illumH = 0;
            id<MTLBuffer> illumBuf = nil;
            int32_t usedAiGainMap = 0;
            float aiPeakQgm = 0.0f;
            std::string itmUsedName = params->enable_color ? "metal-spatial-itm" : "passthrough (Color off)";

            if (effectiveItmMode > 0 && g_gmnet.load(itmPath)) {
                std::vector<float> gmData;
                aiPeakQgm = g_gmnet.infer_frame(
                    static_cast<const __fp16*>(srBuf.contents), srW, srH,
                    effectiveItmMode, gmData, illumW, illumH
                );
                illumBuf = [device newBufferWithLength:gmData.size() * sizeof(float)
                                               options:MTLResourceStorageModeShared];
                std::memcpy(illumBuf.contents, gmData.data(), gmData.size() * sizeof(float));
                usedAiGainMap = 1;
                itmUsedName = g_gmnet.display_name + (effectiveItmMode >= 2 ? " (1/2)" : " (1/4)");
            } else {
                illumW = std::max(16u, srW / 8u);
                illumH = std::max(16u, srH / 8u);
                illumBuf = [device newBufferWithLength:size_t(illumW) * size_t(illumH) * sizeof(float)
                                               options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:g_metal.psoIllum];
                [enc setBuffer:srBuf offset:0 atIndex:0];
                [enc setBuffer:illumBuf offset:0 atIndex:1];
                IllumParams ip{srW, srH, illumW, illumH, 0};
                [enc setBytes:&ip length:sizeof(ip) atIndex:2];
                MTLSize tg = MTLSizeMake(16, 16, 1);
                MTLSize gr = MTLSizeMake((illumW + 15) / 16, (illumH + 15) / 16, 1);
                [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            g_preview_cache.key = cacheKey;
            g_preview_cache.src_w = srcW;
            g_preview_cache.src_h = srcH;
            g_preview_cache.sr_w = srW;
            g_preview_cache.sr_h = srH;
            g_preview_cache.illum_w = illumW;
            g_preview_cache.illum_h = illumH;
            g_preview_cache.ema_hi = emaHi;
            g_preview_cache.use_ai_gainmap = usedAiGainMap;
            g_preview_cache.ai_peak_qgm = aiPeakQgm;
            g_preview_cache.vsr_used = usedName;
            g_preview_cache.itm_used = itmUsedName;
            g_preview_cache.beforeFp16 = beforeBuf;
            g_preview_cache.srFp16 = srBuf;
            g_preview_cache.illumBuf = illumBuf;
        }

        // Choose crisp display resolution (up to preview_max_width, e.g. 1440px, preserving aspect ratio)
        uint32_t maxW = std::max(320u, params->preview_max_width);
        uint32_t outW = std::min(g_preview_cache.sr_w, maxW);
        if (params->enable_vsr && outW < g_preview_cache.src_w) outW = std::min(g_preview_cache.src_w * 2u, maxW);
        uint32_t outH = std::max(2u, uint32_t(std::round(double(outW) * double(g_preview_cache.src_h) / double(g_preview_cache.src_w))));
        outW &= ~1u;
        outH &= ~1u;

        size_t rgbaBytes = size_t(outW) * size_t(outH) * 4;
        id<MTLBuffer> afterRgbaBuf = [device newBufferWithLength:rgbaBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> beforeRgbaBuf = [device newBufferWithLength:rgbaBytes options:MTLResourceStorageModeShared];

        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize gr = MTLSizeMake((outW + 15) / 16, (outH + 15) / 16, 1);

        float peakMult = (params->itm_peak_mult > 1.0f) ? params->itm_peak_mult : 5.0f;
        float log2Peak = std::log2(peakMult);
        int32_t effColor = params->enable_color ? params->color_space : 4;
        float effItmStr = params->enable_color ? params->itm_strength : 0.0f;
        float effGrain = params->enable_color ? params->grain : 0.0f;

        // Render AFTER (True Super-Resolved + AI/Metal SDR-to-HDR/Log) and BEFORE (Original SDR resized) in ONE command buffer!
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_metal.psoFusedPreview];

            // After pass
            FusedPostParams fpAfter{};
            fpAfter.src_w = g_preview_cache.sr_w;
            fpAfter.src_h = g_preview_cache.sr_h;
            fpAfter.dst_w = outW;
            fpAfter.dst_h = outH;
            fpAfter.illum_w = g_preview_cache.illum_w;
            fpAfter.illum_h = g_preview_cache.illum_h;
            fpAfter.batch_offset_elems = 0;
            fpAfter.color_space = effColor;
            fpAfter.itm_strength = effItmStr;
            fpAfter.ema_hi = g_preview_cache.ema_hi;
            fpAfter.grain = effGrain;
            fpAfter.fast_detail = (params->enable_vsr && g_preview_cache.vsr_used == "metal-catmull-rom-detail") ? 0.38f : 0.0f;
            fpAfter.frame_seed = uint32_t(timeBucket + 7);
            fpAfter.chroma_sub_y = 2;
            fpAfter.view_mode = params->enable_color ? params->view_mode : 0;
            fpAfter.use_ai_gainmap = (params->enable_color && g_preview_cache.use_ai_gainmap) ? 1 : 0;
            fpAfter.ai_log2_peak = log2Peak;
            fpAfter.bit_depth_8 = 0;

            [enc setBuffer:g_preview_cache.srFp16 offset:0 atIndex:0];
            [enc setBuffer:g_preview_cache.illumBuf offset:0 atIndex:1];
            [enc setBytes:&fpAfter length:sizeof(fpAfter) atIndex:2];
            [enc setBuffer:afterRgbaBuf offset:0 atIndex:3];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];

            // Before pass (raw original SDR, zero enhancement, Rec.709 passthrough)
            FusedPostParams fpBefore = fpAfter;
            fpBefore.src_w = g_preview_cache.src_w;
            fpBefore.src_h = g_preview_cache.src_h;
            fpBefore.color_space = 4; // Rec.709
            fpBefore.itm_strength = 0.0f;
            fpBefore.grain = 0.0f;
            fpBefore.fast_detail = 0.0f;
            fpBefore.view_mode = 0;
            fpBefore.use_ai_gainmap = 0;

            [enc setBuffer:g_preview_cache.beforeFp16 offset:0 atIndex:0];
            [enc setBuffer:g_preview_cache.illumBuf offset:0 atIndex:1];
            [enc setBytes:&fpBefore length:sizeof(fpBefore) atIndex:2];
            [enc setBuffer:beforeRgbaBuf offset:0 atIndex:3];
            [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];

            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];

        out_result->width = outW;
        out_result->height = outH;
        out_result->sr_width = g_preview_cache.sr_w;
        out_result->sr_height = g_preview_cache.sr_h;
        out_result->cache_hit = cacheHit ? 1 : 0;
        out_result->ai_peak_ev = (params->enable_color && g_preview_cache.use_ai_gainmap)
            ? (g_preview_cache.ai_peak_qgm * log2Peak * effItmStr)
            : 0.0f;
        out_result->rgba_bytes = rgbaBytes;
        out_result->rgba_before = static_cast<uint8_t*>(std::malloc(rgbaBytes));
        out_result->rgba_after = static_cast<uint8_t*>(std::malloc(rgbaBytes));
        std::memcpy(out_result->rgba_before, beforeRgbaBuf.contents, rgbaBytes);
        std::memcpy(out_result->rgba_after, afterRgbaBuf.contents, rgbaBytes);
        std::snprintf(out_result->vsr_used, sizeof(out_result->vsr_used), "%s", g_preview_cache.vsr_used.c_str());
        std::snprintf(out_result->itm_used, sizeof(out_result->itm_used), "%s",
                      params->enable_color ? g_preview_cache.itm_used.c_str() : "passthrough (Color off)");

        auto t1 = std::chrono::steady_clock::now();
        out_result->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}

extern "C" void cine_native_free_preview(CinePreviewResult* res) {
    if (!res) return;
    if (res->rgba_before) { std::free(res->rgba_before); res->rgba_before = nullptr; }
    if (res->rgba_after)  { std::free(res->rgba_after);  res->rgba_after = nullptr; }
}

// ============================================================================
// FULL ZERO-COPY VIDEO EXPORT PIPELINE (VideoToolbox + Metal + MLX C++)
// ============================================================================
extern "C" int32_t cine_native_enhance(
    const CineEnhanceParams* params,
    CineProgressCb progress_cb,
    void* user_data,
    CineEnhanceResult* out_result
) {
    if (!params || !out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    auto fail = [&](const std::string& msg) -> int32_t {
        g_is_exporting.store(false);
        g_pause_requested.store(false);
        std::snprintf(out_result->error_msg, sizeof(out_result->error_msg), "%s", msg.c_str());
        return -1;
    };

    g_cancel_requested.store(false);
    g_pause_requested.store(false);
    g_is_exporting.store(true);
    g_frames_done.store(0);
    g_current_fps.store(0.0);

    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> engLock(g_engine_mtx);

    @autoreleasepool {
        std::string err;
        if (!g_metal.ensure(params->shader_path, err)) return fail(err);
        id<MTLDevice> device = g_metal.device;
        id<MTLCommandQueue> cmdQueue = g_metal.queue;

        CVMetalTextureCacheRef texCache = nullptr;
        if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, device, nullptr, &texCache) != kCVReturnSuccess) {
            return fail("CVMetalTextureCacheCreate failed");
        }

        bool enableVsr = (params->enable_vsr != 0);
        bool enableVfi = (params->enable_vfi != 0);
        bool enableColor = (params->enable_color != 0);

        bool useEsrgan = false;
        if (enableVsr && params->use_realesrgan && params->weights_path && params->weights_path[0] != '\0') {
            useEsrgan = g_vsr.load(params->weights_path);
        }
        std::snprintf(out_result->vsr_used, sizeof(out_result->vsr_used), "%s",
                      !enableVsr ? "passthrough (VSR off)"
                                 : (useEsrgan ? g_vsr.display_name.c_str() : "metal-catmull-rom-detail"));

        bool useGmnet = false;
        if (enableColor && params->itm_mode > 0 && params->itm_weights_path && params->itm_weights_path[0] != '\0') {
            useGmnet = g_gmnet.load(params->itm_weights_path);
        }
        std::snprintf(out_result->itm_used, sizeof(out_result->itm_used), "%s",
                      !enableColor ? "passthrough (Color off)"
                                   : (useGmnet ? (g_gmnet.display_name + (params->itm_mode >= 2 ? " (1/2)" : " (1/4)")).c_str()
                                               : "metal-spatial-itm"));

        NSURL* inUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:params->input_path]];
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:inUrl options:nil];

        NSArray<AVAssetTrack*>* videoTracks = [asset tracksWithMediaType:AVMediaTypeVideo];
        if (videoTracks.count == 0) { CFRelease(texCache); return fail("No video track found in input file"); }
        AVAssetTrack* videoTrack = videoTracks.firstObject;
        NSArray<AVAssetTrack*>* audioTracks = [asset tracksWithMediaType:AVMediaTypeAudio];
        AVAssetTrack* audioTrack = (audioTracks.count > 0 && params->audio_mode != 2) ? audioTracks.firstObject : nil;

        CGSize natSize = videoTrack.naturalSize;
        CGRect transformed = CGRectApplyAffineTransform(CGRectMake(0, 0, natSize.width, natSize.height), videoTrack.preferredTransform);
        uint32_t srcW = uint32_t(std::round(std::fabs(transformed.size.width)));
        uint32_t srcH = uint32_t(std::round(std::fabs(transformed.size.height)));
        if (srcW == 0 || srcH == 0) { srcW = uint32_t(natSize.width); srcH = uint32_t(natSize.height); }
        uint32_t outW = enableVsr ? (params->target_width & ~1u) : (srcW & ~1u);
        uint32_t outH = enableVsr ? (params->target_height & ~1u) : (srcH & ~1u);
        if (outW < 2) outW = srcW & ~1u;
        if (outH < 2) outH = srcH & ~1u;

        double srcFps = videoTrack.nominalFrameRate > 0 ? double(videoTrack.nominalFrameRate) : 30.0;
        double durationSec = CMTimeGetSeconds(asset.duration);
        double targetFps = (enableVfi && params->target_fps > 0.5) ? std::clamp(params->target_fps, 1.0, 240.0) : srcFps;
        bool needVfi = enableVfi && (std::fabs(targetFps - srcFps) > 0.25);
        uint32_t expectedOutFrames = std::max(1u, uint32_t(std::round(durationSec * targetFps)));
        g_frames_total.store(expectedOutFrames);

        std::snprintf(out_result->vfi_used, sizeof(out_result->vfi_used), "%s",
                      needVfi ? "metal-pyramid4-bidirectional-flow" : "passthrough (source fps)");

        NSError* nsErr = nil;
        AVAssetReader* reader = [AVAssetReader assetReaderWithAsset:asset error:&nsErr];
        if (!reader) { CFRelease(texCache); return fail(std::string("AVAssetReader init failed: ") + nsErr.localizedDescription.UTF8String); }

        NSDictionary* decSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        AVAssetReaderTrackOutput* videoOut = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:videoTrack outputSettings:decSettings];
        videoOut.alwaysCopiesSampleData = NO;
        [reader addOutput:videoOut];

        bool isProRes = (params->codec == 1 || params->codec == 2 || params->codec == 3);
        bool useMp4 = (params->container == 1) && !isProRes;
        AVFileType fileType = useMp4 ? AVFileTypeMPEG4 : AVFileTypeQuickTimeMovie;

        // Audio decode settings: passthrough vs re-encode AAC 320kbps
        bool reencodeAudioAac = (params->audio_mode == 1);
        if (audioTrack && !reencodeAudioAac && useMp4) {
            // MP4 container cannot mux raw LPCM audio; gracefully switch to AAC 320kbps
            CMFormatDescriptionRef afmt = (__bridge CMFormatDescriptionRef)audioTrack.formatDescriptions.firstObject;
            if (afmt) {
                FourCharCode sub = CMFormatDescriptionGetMediaSubType(afmt);
                if (sub == kAudioFormatLinearPCM) reencodeAudioAac = true;
            }
        }
        AVAssetReaderTrackOutput* audioOut = nil;
        if (audioTrack) {
            NSDictionary* audioDecSettings = reencodeAudioAac
                ? @{
                    AVFormatIDKey: @(kAudioFormatLinearPCM),
                    AVLinearPCMBitDepthKey: @16,
                    AVLinearPCMIsBigEndianKey: @NO,
                    AVLinearPCMIsFloatKey: @NO,
                    AVLinearPCMIsNonInterleaved: @NO,
                }
                : nil;
            audioOut = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:audioTrack outputSettings:audioDecSettings];
            audioOut.alwaysCopiesSampleData = NO;
            [reader addOutput:audioOut];
        }

        NSURL* outUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:params->output_path]];
        [[NSFileManager defaultManager] removeItemAtURL:outUrl error:nil];

        AVAssetWriter* writer = [AVAssetWriter assetWriterWithURL:outUrl fileType:fileType error:&nsErr];
        if (!writer) { CFRelease(texCache); return fail(std::string("AVAssetWriter init failed: ") + nsErr.localizedDescription.UTF8String); }

        int32_t effColorSpace = enableColor ? params->color_space : 4;
        float effItmStrength = enableColor ? params->itm_strength : 0.0f;
        float effGrain = enableColor ? params->grain : 0.0f;
        float log2Peak = std::log2((params->itm_peak_mult > 1.0f) ? params->itm_peak_mult : 5.0f);

        // Exact NCLC Color Metadata for True HDR10 PQ / HLG / Apple Log / DWG / Rec.709
        NSDictionary* colorProps = nil;
        if (effColorSpace == 0) {
            colorProps = @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_SMPTE_ST_2084_PQ,
            };
        } else if (effColorSpace == 1) {
            colorProps = @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_2100_HLG,
            };
        } else if (effColorSpace == 2 || effColorSpace == 3) {
            colorProps = @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_Linear,
            };
        } else {
            colorProps = @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            };
        }

        NSMutableDictionary* writerSettings = [NSMutableDictionary dictionary];
        writerSettings[AVVideoWidthKey] = @(outW);
        writerSettings[AVVideoHeightKey] = @(outH);
        writerSettings[AVVideoColorPropertiesKey] = colorProps;

        OSType outPixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
        uint32_t chromaSubY = 2;
        int32_t bitDepth8 = 0;

        if (params->codec == 0) {
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeHEVC;
            NSMutableDictionary* comp = [NSMutableDictionary dictionary];
            comp[AVVideoExpectedSourceFrameRateKey] = @(targetFps);
            comp[AVVideoAllowFrameReorderingKey] = @YES;
            if (params->bitrate_kbps > 0) {
                comp[AVVideoAverageBitRateKey] = @(uint64_t(params->bitrate_kbps) * 1000ULL);
            } else {
                double qNorm = std::clamp(double(params->quality) / 100.0, 0.05, 1.0);
                comp[AVVideoQualityKey] = @(qNorm);
            }
            if (params->keyframe_interval > 0) {
                comp[AVVideoMaxKeyFrameIntervalKey] = @(params->keyframe_interval);
            }
            // Support 10-bit 4:2:2 when hardware supports it (M4+), with safe Main10 4:2:0 fallback on M1/M2/M3
            bool tried422 = false;
            if (params->chroma_422 != 0) {
                comp[AVVideoProfileLevelKey] = @"HEVC_Main42210_AutoLevel";
                writerSettings[AVVideoCompressionPropertiesKey] = comp;
                if ([writer canApplyOutputSettings:writerSettings forMediaType:AVMediaTypeVideo]) {
                    outPixFmt = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange;
                    chromaSubY = 1;
                    tried422 = true;
                }
            }
            if (!tried422) {
                comp[AVVideoProfileLevelKey] = (id)kVTProfileLevel_HEVC_Main10_AutoLevel;
                writerSettings[AVVideoCompressionPropertiesKey] = comp;
                outPixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
                chromaSubY = 2;
            }
        } else if (params->codec == 1) {
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeAppleProRes422LT;
            outPixFmt = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange;
            chromaSubY = 1;
        } else if (params->codec == 2) {
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeAppleProRes422HQ;
            outPixFmt = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange;
            chromaSubY = 1;
        } else if (params->codec == 3) {
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeAppleProRes422;
            outPixFmt = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange;
            chromaSubY = 1;
        } else {
            // H.264 8-bit High Profile hardware encoder
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeH264;
            NSMutableDictionary* comp = [NSMutableDictionary dictionary];
            comp[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel;
            comp[AVVideoExpectedSourceFrameRateKey] = @(targetFps);
            comp[AVVideoAllowFrameReorderingKey] = @YES;
            if (params->bitrate_kbps > 0) {
                comp[AVVideoAverageBitRateKey] = @(uint64_t(params->bitrate_kbps) * 1000ULL);
            } else {
                // H.264 VideoToolbox favors explicit target bitrate derived from resolution + quality
                double baseKbps = double(outW) * double(outH) * targetFps * 0.00016;
                double qScale = std::pow(1.03, double(params->quality) - 68.0);
                uint64_t estBps = std::max<uint64_t>(2000000ULL, uint64_t(baseKbps * qScale * 1000.0));
                comp[AVVideoAverageBitRateKey] = @(estBps);
            }
            if (params->keyframe_interval > 0) {
                comp[AVVideoMaxKeyFrameIntervalKey] = @(params->keyframe_interval);
            }
            writerSettings[AVVideoCompressionPropertiesKey] = comp;
            outPixFmt = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
            chromaSubY = 2;
            bitDepth8 = 1;
        }

        AVAssetWriterInput* videoIn = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:writerSettings];
        videoIn.expectsMediaDataInRealTime = NO;
        NSDictionary* pbAttrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(outPixFmt),
            (id)kCVPixelBufferWidthKey: @(outW),
            (id)kCVPixelBufferHeightKey: @(outH),
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:videoIn
                                                                             sourcePixelBufferAttributes:pbAttrs];
        [writer addInput:videoIn];

        AVAssetWriterInput* audioIn = nil;
        if (audioTrack) {
            if (reencodeAudioAac) {
                NSDictionary* aacSettings = @{
                    AVFormatIDKey: @(kAudioFormatMPEG4AAC),
                    AVSampleRateKey: @48000,
                    AVNumberOfChannelsKey: @2,
                    AVEncoderBitRateKey: @320000,
                };
                audioIn = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:aacSettings];
            } else {
                CMFormatDescriptionRef fmt = (__bridge CMFormatDescriptionRef)audioTrack.formatDescriptions.firstObject;
                audioIn = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio outputSettings:nil sourceFormatHint:fmt];
            }
            audioIn.expectsMediaDataInRealTime = NO;
            [writer addInput:audioIn];
        }

        if (![reader startReading]) { CFRelease(texCache); return fail("AVAssetReader startReading failed"); }
        if (![writer startWriting]) { CFRelease(texCache); return fail("AVAssetWriter startWriting failed"); }
        [writer startSessionAtSourceTime:kCMTimeZero];

        // Cap batch size to 1 for heavy 23-block RRDBNet to keep VRAM smooth
        uint32_t batchSize = (useEsrgan && g_vsr.kind == UnifiedMlxVSR::Kind::RRDBNet && g_vsr.num_blocks >= 12)
            ? 1u
            : std::clamp(params->batch_size, 1u, 8u);

        size_t frameElems = size_t(srcW) * size_t(srcH) * 3;
        size_t frameBytes = frameElems * sizeof(__fp16);
        size_t batchBytes = frameBytes * batchSize;

        std::vector<id<MTLBuffer>> freePool;
        for (int i = 0; i < 3; ++i) {
            freePool.push_back([device newBufferWithLength:batchBytes options:MTLResourceStorageModeShared]);
        }

        std::mutex qMtx;
        std::condition_variable qCv;
        std::deque<WorkBatch> readyQueue;
        bool decodeDone = false;
        std::atomic<bool> hasError{false};
        std::string threadError;
        std::atomic<uint32_t> framesInCount{0};

        std::thread audioThread;
        if (audioOut && audioIn) {
            audioThread = std::thread([&]() {
                @autoreleasepool {
                    while (!hasError.load() && !g_cancel_requested.load()) {
                        CMSampleBufferRef sbuf = [audioOut copyNextSampleBuffer];
                        if (!sbuf) break;
                        while (!audioIn.readyForMoreMediaData && !hasError.load() && !g_cancel_requested.load()) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        if (!hasError.load() && !g_cancel_requested.load()) [audioIn appendSampleBuffer:sbuf];
                        CFRelease(sbuf);
                    }
                    [audioIn markAsFinished];
                }
            });
        }

        std::thread decodeThread([&]() {
            @autoreleasepool {
                id<MTLBuffer> prevFrameBuf = [device newBufferWithLength:frameBytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> curFrameBuf = [device newBufferWithLength:frameBytes options:MTLResourceStorageModeShared];
                bool hasPrev = false;
                CMTime prevPts = kCMTimeZero;
                float emaHi = 0.85f;
                bool emaInit = false;
                uint32_t globalOutIdx = 0;

                auto acquireBatchBuf = [&]() -> id<MTLBuffer> {
                    std::unique_lock<std::mutex> lk(qMtx);
                    qCv.wait(lk, [&]() { return !freePool.empty() || hasError.load() || g_cancel_requested.load(); });
                    if (hasError.load() || g_cancel_requested.load()) return nil;
                    id<MTLBuffer> b = freePool.back();
                    freePool.pop_back();
                    return b;
                };

                WorkBatch curBatch;
                curBatch.inBuf = acquireBatchBuf();

                auto flushBatch = [&]() {
                    if (curBatch.count == 0) return;
                    { std::lock_guard<std::mutex> lk(qMtx); readyQueue.push_back(std::move(curBatch)); }
                    qCv.notify_all();
                    curBatch = WorkBatch{};
                    curBatch.inBuf = acquireBatchBuf();
                };

                auto pushFrameToBatch = [&](id<MTLBuffer> srcSingleBuf, CMTime pts, bool cut) {
                    if (!curBatch.inBuf || hasError.load() || g_cancel_requested.load()) return;
                    const __fp16* ptr = static_cast<const __fp16*>(srcSingleBuf.contents);
                    float curHi = estimate_highlight_anchor_fp16(ptr, srcW, srcH);
                    emaHi = (cut || !emaInit) ? curHi : (0.85f * emaHi + 0.15f * curHi);
                    emaInit = true;
                    std::memcpy(static_cast<char*>(curBatch.inBuf.contents) + curBatch.count * frameBytes,
                                srcSingleBuf.contents, frameBytes);
                    curBatch.pts.push_back(pts);
                    curBatch.ema_hi.push_back(emaHi);
                    curBatch.frame_idx.push_back(globalOutIdx++);
                    curBatch.is_cut.push_back(cut ? 1 : 0);
                    curBatch.count++;
                    if (curBatch.count >= batchSize) flushBatch();
                };

                id<MTLBuffer> vfiTempBuf = needVfi ? [device newBufferWithLength:frameBytes options:MTLResourceStorageModeShared] : nil;
                PyramidVfiContext pyrVfi;
                if (needVfi) {
                    pyrVfi.init(device, srcW, srcH);
                }
                double nextOutTime = 0.0;
                double outDt = 1.0 / targetFps;
                bool outTimeInit = false;

                while (!hasError.load() && !g_cancel_requested.load()) {
                    while (g_pause_requested.load() && !g_cancel_requested.load() && !hasError.load()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    }
                    if (g_cancel_requested.load() || hasError.load()) break;

                    CMSampleBufferRef sample = [videoOut copyNextSampleBuffer];
                    if (!sample) break;
                    CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sample);
                    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sample);
                    if (!imgBuf) { CFRelease(sample); continue; }

                    CVMetalTextureRef cvTex = nullptr;
                    if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, texCache, imgBuf, nullptr,
                            MTLPixelFormatBGRA8Unorm, srcW, srcH, 0, &cvTex) != kCVReturnSuccess || !cvTex) {
                        CFRelease(sample);
                        hasError = true;
                        threadError = "CVMetalTextureCacheCreateTextureFromImage failed on decode";
                        break;
                    }
                    id<MTLTexture> inTex = CVMetalTextureGetTexture(cvTex);
                    id<MTLCommandBuffer> cb = [cmdQueue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:g_metal.psoExtract];
                    [enc setTexture:inTex atIndex:0];
                    [enc setBuffer:curFrameBuf offset:0 atIndex:0];
                    ExtractParams ep{srcW, srcH, 0};
                    [enc setBytes:&ep length:sizeof(ep) atIndex:1];
                    MTLSize tg = MTLSizeMake(16, 16, 1);
                    MTLSize grid = MTLSizeMake((srcW + 15) / 16, (srcH + 15) / 16, 1);
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    CFRelease(cvTex);
                    CFRelease(sample);
                    framesInCount.fetch_add(1);

                    double tCur = CMTimeGetSeconds(pts);
                    if (!hasPrev) {
                        if (!outTimeInit) { nextOutTime = tCur; outTimeInit = true; }
                        if (!needVfi) {
                            pushFrameToBatch(curFrameBuf, pts, true);
                        } else {
                            pushFrameToBatch(curFrameBuf, CMTimeMakeWithSeconds(nextOutTime, 60000), true);
                            nextOutTime += outDt;
                        }
                        std::swap(prevFrameBuf, curFrameBuf);
                        prevPts = pts;
                        hasPrev = true;
                    } else {
                        bool cut = detect_scene_cut_fp16(
                            static_cast<const __fp16*>(prevFrameBuf.contents),
                            static_cast<const __fp16*>(curFrameBuf.contents), srcW, srcH);
                        if (!needVfi) {
                            pushFrameToBatch(curFrameBuf, pts, cut);
                        } else {
                            double tPrev = CMTimeGetSeconds(prevPts);
                            double span = (tCur > tPrev + 1e-6) ? (tCur - tPrev) : (1.0 / srcFps);
                            bool firstCut = false;
                            bool flowComputedForPair = false;
                            while (nextOutTime <= tCur + 1e-4 && !g_cancel_requested.load() && !hasError.load()) {
                                float alpha = float(std::clamp((nextOutTime - tPrev) / span, 0.0, 1.0));
                                CMTime outPts = CMTimeMakeWithSeconds(nextOutTime, 60000);
                                bool isCut = cut && !firstCut;
                                if (alpha <= 0.02f) pushFrameToBatch(prevFrameBuf, outPts, isCut);
                                else if (alpha >= 0.98f) pushFrameToBatch(curFrameBuf, outPts, isCut);
                                else if (cut) pushFrameToBatch(alpha < 0.5f ? prevFrameBuf : curFrameBuf, outPts, isCut);
                                else {
                                    if (!flowComputedForPair) {
                                        pyrVfi.compute_bidirectional_flow(cmdQueue, g_metal, prevFrameBuf, curFrameBuf);
                                        flowComputedForPair = true;
                                    }
                                    pyrVfi.synthesize(cmdQueue, g_metal, prevFrameBuf, curFrameBuf, alpha, vfiTempBuf);
                                    pushFrameToBatch(vfiTempBuf, outPts, false);
                                }
                                if (isCut) firstCut = true;
                                nextOutTime += outDt;
                            }
                        }
                        std::swap(prevFrameBuf, curFrameBuf);
                        prevPts = pts;
                    }
                }

                if (hasPrev && needVfi && !hasError.load() && !g_cancel_requested.load()) {
                    while (nextOutTime < durationSec - 0.5 * outDt && !g_cancel_requested.load()) {
                        pushFrameToBatch(prevFrameBuf, CMTimeMakeWithSeconds(nextOutTime, 60000), false);
                        nextOutTime += outDt;
                    }
                }
                flushBatch();
                if (curBatch.inBuf) { std::lock_guard<std::mutex> lk(qMtx); freePool.push_back(curBatch.inBuf); }
                { std::lock_guard<std::mutex> lk(qMtx); decodeDone = true; }
                qCv.notify_all();
            }
        });

        uint32_t framesOutCount = 0;
        double peakMlxMb = 0.0;
        auto lastReport = std::chrono::steady_clock::now();
        id<MTLBuffer> fallbackPostBuf = nil;
        id<MTLBuffer> illumBuf = nil;
        std::vector<float> prevGmEma;
        uint32_t prevGmW = 0, prevGmH = 0;

        while (!hasError.load() && !g_cancel_requested.load()) {
            WorkBatch batch;
            {
                std::unique_lock<std::mutex> lk(qMtx);
                qCv.wait(lk, [&]() { return !readyQueue.empty() || decodeDone || hasError.load() || g_cancel_requested.load(); });
                if (readyQueue.empty()) {
                    if (decodeDone || hasError.load() || g_cancel_requested.load()) break;
                    continue;
                }
                batch = std::move(readyQueue.front());
                readyQueue.pop_front();
            }

            uint32_t vsrW = srcW, vsrH = srcH;
            id<MTLBuffer> postSrcBuf = batch.inBuf;
            std::unique_ptr<mx::array> mlxHold;
            float fastDetail = 0.0f;

            if (useEsrgan) {
                id<MTLBuffer> keepRef = batch.inBuf;
                mx::array inArr(keepRef.contents, {int(batch.count), int(srcH), int(srcW), 3}, mx::float16, [](void*) {});
                mx::array srOut = g_vsr.forward_batch(inArr, int(params->tile_size));
                mx::eval(srOut);

                double curMb = double(mx::get_active_memory()) / (1024.0 * 1024.0);
                double pkMb = double(mx::get_peak_memory()) / (1024.0 * 1024.0);
                peakMlxMb = std::max(peakMlxMb, std::max(curMb, pkMb));

                vsrH = uint32_t(srOut.shape(1));
                vsrW = uint32_t(srOut.shape(2));
                mlxHold = std::make_unique<mx::array>(std::move(srOut));

                void* rawPtr = mlxHold->data<void>();
                size_t totalBytes = mlxHold->nbytes();
                if ((reinterpret_cast<uintptr_t>(rawPtr) % 4096) == 0 && (totalBytes % 4096) == 0) {
                    postSrcBuf = [device newBufferWithBytesNoCopy:rawPtr length:totalBytes
                                                          options:MTLResourceStorageModeShared deallocator:nil];
                } else {
                    if (!fallbackPostBuf || fallbackPostBuf.length < totalBytes) {
                        fallbackPostBuf = [device newBufferWithLength:totalBytes options:MTLResourceStorageModeShared];
                    }
                    std::memcpy(fallbackPostBuf.contents, rawPtr, totalBytes);
                    postSrcBuf = fallbackPostBuf;
                }
            } else if (enableVsr) {
                double ratio = std::max(double(outH) / double(std::max(1u, srcH)), 1.0);
                fastDetail = float(std::min(0.55, 0.22 * std::log2(ratio + 1.0)));
            }

            size_t vsrFrameElems = size_t(vsrW) * size_t(vsrH) * 3;
            uint32_t uvW = outW / 2;
            uint32_t uvH = outH / chromaSubY;
            MTLSize tg = MTLSizeMake(16, 16, 1);
            MTLSize postGrid = MTLSizeMake((uvW + 15) / 16, (uvH + 15) / 16, 1);
            MTLPixelFormat yFmt = (bitDepth8 != 0) ? MTLPixelFormatR8Unorm : MTLPixelFormatR16Unorm;
            MTLPixelFormat uvFmt = (bitDepth8 != 0) ? MTLPixelFormatRG8Unorm : MTLPixelFormatRG16Unorm;

            for (uint32_t b = 0; b < batch.count; ++b) {
                if (g_cancel_requested.load() || hasError.load()) break;
                while (!videoIn.readyForMoreMediaData && !hasError.load() && !g_cancel_requested.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (hasError.load() || g_cancel_requested.load()) break;

                uint32_t offsetElems = uint32_t(size_t(b) * vsrFrameElems);
                uint32_t illumW = std::max(16u, vsrW / 8u);
                uint32_t illumH = std::max(16u, vsrH / 8u);
                int32_t frameUseAiGm = 0;

                if (useGmnet && enableColor) {
                    const __fp16* framePtr = static_cast<const __fp16*>(postSrcBuf.contents) + offsetElems;
                    std::vector<float> gmData;
                    g_gmnet.infer_frame(framePtr, vsrW, vsrH, params->itm_mode, gmData, illumW, illumH);

                    // Temporal EMA smoothing on Gain Map eliminates video flicker (auto-resets on scene cut!)
                    bool isCut = (b < batch.is_cut.size()) && (batch.is_cut[b] != 0);
                    if (!isCut && prevGmW == illumW && prevGmH == illumH && prevGmEma.size() == gmData.size()) {
                        for (size_t i = 0; i < gmData.size(); ++i) {
                            float sm = 0.68f * prevGmEma[i] + 0.32f * gmData[i];
                            prevGmEma[i] = sm;
                            gmData[i] = sm;
                        }
                    } else {
                        prevGmEma = gmData;
                        prevGmW = illumW;
                        prevGmH = illumH;
                    }

                    size_t gmBytes = gmData.size() * sizeof(float);
                    if (!illumBuf || illumBuf.length < gmBytes) {
                        illumBuf = [device newBufferWithLength:gmBytes options:MTLResourceStorageModeShared];
                    }
                    std::memcpy(illumBuf.contents, gmData.data(), gmBytes);
                    frameUseAiGm = 1;

                    double curMb = double(mx::get_active_memory()) / (1024.0 * 1024.0);
                    double pkMb = double(mx::get_peak_memory()) / (1024.0 * 1024.0);
                    peakMlxMb = std::max(peakMlxMb, std::max(curMb, pkMb));
                } else {
                    size_t illumBytes = size_t(illumW) * size_t(illumH) * sizeof(float);
                    if (!illumBuf || illumBuf.length < illumBytes) {
                        illumBuf = [device newBufferWithLength:illumBytes options:MTLResourceStorageModeShared];
                    }
                }

                CVPixelBufferRef outPb = nullptr;
                if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, adaptor.pixelBufferPool, &outPb) != kCVReturnSuccess || !outPb) {
                    hasError = true; threadError = "CVPixelBufferPoolCreatePixelBuffer failed"; break;
                }

                CVMetalTextureRef cvYTex = nullptr, cvUvTex = nullptr;
                CVReturn rY = CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, texCache, outPb, nullptr,
                    yFmt, outW, outH, 0, &cvYTex);
                CVReturn rUV = CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, texCache, outPb, nullptr,
                    uvFmt, uvW, uvH, 1, &cvUvTex);
                if (rY != kCVReturnSuccess || rUV != kCVReturnSuccess || !cvYTex || !cvUvTex) {
                    if (cvYTex) CFRelease(cvYTex);
                    if (cvUvTex) CFRelease(cvUvTex);
                    CVPixelBufferRelease(outPb);
                    hasError = true; threadError = "Output Metal texture bind failed"; break;
                }

                id<MTLTexture> yTex = CVMetalTextureGetTexture(cvYTex);
                id<MTLTexture> uvTex = CVMetalTextureGetTexture(cvUvTex);

                FusedPostParams fp{};
                fp.src_w = vsrW; fp.src_h = vsrH;
                fp.dst_w = outW; fp.dst_h = outH;
                fp.illum_w = illumW; fp.illum_h = illumH;
                fp.batch_offset_elems = offsetElems;
                fp.color_space = effColorSpace;
                fp.itm_strength = effItmStrength;
                fp.ema_hi = batch.ema_hi[b];
                fp.grain = effGrain;
                fp.fast_detail = fastDetail;
                fp.frame_seed = batch.frame_idx[b];
                fp.chroma_sub_y = chromaSubY;
                fp.view_mode = 0;
                fp.use_ai_gainmap = frameUseAiGm;
                fp.ai_log2_peak = log2Peak;
                fp.bit_depth_8 = bitDepth8;

                // GPU Command Buffer: (Optional Metal Illum Pass) -> Fused Resize + AI/Metal HDR/Log + P010/P210/NV12
                id<MTLCommandBuffer> pcb = [cmdQueue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                    if (frameUseAiGm == 0 && enableColor && effItmStrength > 1e-4f) {
                        IllumParams ip{vsrW, vsrH, illumW, illumH, offsetElems};
                        MTLSize illumGrid = MTLSizeMake((illumW + 15) / 16, (illumH + 15) / 16, 1);
                        [penc setComputePipelineState:g_metal.psoIllum];
                        [penc setBuffer:postSrcBuf offset:0 atIndex:0];
                        [penc setBuffer:illumBuf offset:0 atIndex:1];
                        [penc setBytes:&ip length:sizeof(ip) atIndex:2];
                        [penc dispatchThreadgroups:illumGrid threadsPerThreadgroup:tg];
                    }

                    [penc setComputePipelineState:g_metal.psoFusedExport];
                    [penc setBuffer:postSrcBuf offset:0 atIndex:0];
                    [penc setBuffer:illumBuf offset:0 atIndex:1];
                    [penc setBytes:&fp length:sizeof(fp) atIndex:2];
                    [penc setTexture:yTex atIndex:0];
                    [penc setTexture:uvTex atIndex:1];
                    [penc dispatchThreadgroups:postGrid threadsPerThreadgroup:tg];
                    [penc endEncoding];
                }
                [pcb commit];
                [pcb waitUntilCompleted];

                CFRelease(cvYTex);
                CFRelease(cvUvTex);

                BOOL ok = [adaptor appendPixelBuffer:outPb withPresentationTime:batch.pts[b]];
                CVPixelBufferRelease(outPb);
                if (!ok) {
                    hasError = true;
                    threadError = std::string("AVAssetWriter appendPixelBuffer failed: ") +
                                  (writer.error ? writer.error.localizedDescription.UTF8String : "unknown");
                    break;
                }

                framesOutCount++;
                g_frames_done.store(framesOutCount);
                auto now = std::chrono::steady_clock::now();
                double elapsedNow = std::max(std::chrono::duration<double>(now - t0).count(), 1e-4);
                double curFpsVal = double(framesOutCount) / elapsedNow;
                g_current_fps.store(curFpsVal);
                if (progress_cb && (std::chrono::duration<double>(now - lastReport).count() >= 0.12 || framesOutCount == 1)) {
                    double activeMb = double(mx::get_active_memory()) / (1024.0 * 1024.0);
                    progress_cb(framesOutCount, expectedOutFrames, curFpsVal, activeMb, user_data);
                    lastReport = now;
                }
            }

            mlxHold.reset();
            { std::lock_guard<std::mutex> lk(qMtx); freePool.push_back(batch.inBuf); }
            qCv.notify_all();
        }

        if (decodeThread.joinable()) decodeThread.join();
        if (audioThread.joinable()) audioThread.join();

        bool wasCancelled = g_cancel_requested.load();
        if (wasCancelled) {
            [writer cancelWriting];
            [[NSFileManager defaultManager] removeItemAtURL:outUrl error:nil];
        } else {
            [videoIn markAsFinished];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        }

        CVMetalTextureCacheFlush(texCache, 0);
        CFRelease(texCache);
        mx::clear_cache();
        g_is_exporting.store(false);
        g_pause_requested.store(false);
        g_current_fps.store(0.0);

        if (wasCancelled) { out_result->cancelled = 1; out_result->frames_out = framesOutCount; return 0; }
        if (hasError.load()) return fail(threadError);
        if (writer.status != AVAssetWriterStatusCompleted) {
            return fail(std::string("AVAssetWriter did not complete: ") +
                        (writer.error ? writer.error.localizedDescription.UTF8String : "unknown"));
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::max(std::chrono::duration<double>(t1 - t0).count(), 1e-4);
        out_result->frames_in = framesInCount.load();
        out_result->frames_out = framesOutCount;
        out_result->elapsed_sec = elapsed;
        out_result->avg_fps = double(framesOutCount) / elapsed;
        out_result->peak_mlx_mem_mb = peakMlxMb;
    }
    return 0;
}

extern "C" int32_t cine_native_probe_media(const char* input_path, CineMediaProbe* out_probe) {
    if (!input_path || !out_probe) return -1;
    std::memset(out_probe, 0, sizeof(*out_probe));
    auto fail = [&](const std::string& msg) -> int32_t {
        std::snprintf(out_probe->error_msg, sizeof(out_probe->error_msg), "%s", msg.c_str());
        return -1;
    };

    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:input_path];
        if (!nsPath || ![[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
            return fail("找不到该视频文件");
        }
        NSURL* url = [NSURL fileURLWithPath:nsPath];
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url
                                                options:@{AVURLAssetPreferPreciseDurationAndTimingKey: @YES}];
        NSArray<AVAssetTrack*>* videoTracks = [asset tracksWithMediaType:AVMediaTypeVideo];
        if (videoTracks.count == 0) {
            return fail("系统 AVFoundation 无法识别此容器或未找到视频轨道（请确认是 MP4 / MOV 等 macOS 原生支持的封装）");
        }
        AVAssetTrack* vTrack = videoTracks.firstObject;
        CGSize natSize = vTrack.naturalSize;
        CGRect transformed = CGRectApplyAffineTransform(
            CGRectMake(0, 0, natSize.width, natSize.height),
            vTrack.preferredTransform
        );
        uint32_t w = uint32_t(std::llround(std::fabs(transformed.size.width)));
        uint32_t h = uint32_t(std::llround(std::fabs(transformed.size.height)));
        if (w == 0 || h == 0) {
            w = uint32_t(std::llround(std::fabs(natSize.width)));
            h = uint32_t(std::llround(std::fabs(natSize.height)));
        }
        if (w == 0 || h == 0) {
            return fail("无法读取有效的视频分辨率");
        }

        double fps = double(vTrack.nominalFrameRate);
        if (!(fps > 0.1 && fps < 1000.0)) {
            double minDt = CMTimeGetSeconds(vTrack.minFrameDuration);
            if (minDt > 0.001 && minDt < 10.0) {
                fps = 1.0 / minDt;
            } else {
                fps = 24.0;
            }
        }

        double duration = CMTimeGetSeconds(asset.duration);
        if (!(duration > 0.0) || std::isnan(duration) || std::isinf(duration)) {
            duration = CMTimeGetSeconds(vTrack.timeRange.duration);
        }
        if (!(duration > 0.0) || std::isnan(duration) || std::isinf(duration)) {
            duration = 0.0;
        }

        NSArray<AVAssetTrack*>* audioTracks = [asset tracksWithMediaType:AVMediaTypeAudio];
        int32_t hasAudio = (audioTracks.count > 0) ? 1 : 0;

        std::string codecStr = "unknown";
        std::string pixFmtStr = "yuv420p";
        if (vTrack.formatDescriptions.count > 0) {
            CMFormatDescriptionRef desc = (__bridge CMFormatDescriptionRef)vTrack.formatDescriptions.firstObject;
            FourCharCode sub = CMFormatDescriptionGetMediaSubType(desc);
            switch (sub) {
                case 'avc1':
                case 'avc3':
                    codecStr = "h264";
                    break;
                case 'hvc1':
                case 'hev1':
                    codecStr = "hevc";
                    break;
                case 'apch':
                case 'apcn':
                case 'apcs':
                case 'apco':
                case 'ap4h':
                case 'ap4x':
                    codecStr = "prores";
                    pixFmtStr = "yuv422p10le";
                    break;
                case 'av01':
                    codecStr = "av1";
                    break;
                case 'vp09':
                    codecStr = "vp9";
                    break;
                default: {
                    char fcc[5] = {
                        char((sub >> 24) & 0xFF),
                        char((sub >> 16) & 0xFF),
                        char((sub >> 8) & 0xFF),
                        char(sub & 0xFF),
                        '\0'
                    };
                    codecStr = fcc;
                    break;
                }
            }
            CFNumberRef bitsRef = (CFNumberRef)CMFormatDescriptionGetExtension(
                desc, kCMFormatDescriptionExtension_BitsPerComponent);
            int bits = 0;
            if (bitsRef && CFNumberGetValue(bitsRef, kCFNumberIntType, &bits) && bits >= 10) {
                if (pixFmtStr == "yuv420p") pixFmtStr = "yuv420p10le";
            } else {
                CFStringRef xfer = (CFStringRef)CMFormatDescriptionGetExtension(
                    desc, kCMFormatDescriptionExtension_TransferFunction);
                if (xfer && (CFEqual(xfer, kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ) ||
                             CFEqual(xfer, kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG))) {
                    if (pixFmtStr == "yuv420p") pixFmtStr = "yuv420p10le";
                }
            }
        }

        out_probe->width = w;
        out_probe->height = h;
        out_probe->fps = fps;
        out_probe->duration = duration;
        out_probe->has_audio = hasAudio;
        std::snprintf(out_probe->codec_name, sizeof(out_probe->codec_name), "%s", codecStr.c_str());
        std::snprintf(out_probe->pix_fmt, sizeof(out_probe->pix_fmt), "%s", pixFmtStr.c_str());
    }
    return 0;
}
