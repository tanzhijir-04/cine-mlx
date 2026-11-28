#import <AVFoundation/AVFoundation.h>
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

struct VfiParams {
    uint32_t width;
    uint32_t height;
    float t;
    uint32_t out_offset;
};

struct FusedPostParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t batch_offset_elems;
    int32_t color_space;
    float itm_strength;
    float ema_hi;
    float grain;
    float fast_detail;
    uint32_t frame_seed;
    uint32_t chroma_sub_y;
};

// ============================================================================
// Native C++ MLX Real-ESRGAN (SRVGGNetCompact) with mx::compile + Micro-Batch
// ============================================================================
struct SRVGGNetCompact {
    int upscale = 4;
    std::vector<mx::array> conv_w;
    std::vector<mx::array> conv_b;
    std::vector<mx::array> prelu_a;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_fn;
    bool loaded = false;

    bool load(const std::string& weights_path) {
        if (weights_path.empty()) return false;
        std::ifstream f(weights_path);
        if (!f.good()) return false;
        f.close();

        try {
            auto [raw, meta] = mx::load_safetensors(weights_path);
            if (raw.empty()) return false;

            std::set<int> conv_indices;
            std::string prefix;
            for (const auto& [k, v] : raw) {
                for (const char* cand : {"body.", "convs."}) {
                    std::string cs(cand);
                    if (k.rfind(cs, 0) == 0 && k.size() > cs.size() + 7 &&
                        k.compare(k.size() - 7, 7, ".weight") == 0 && v.ndim() == 4) {
                        std::string mid = k.substr(cs.size(), k.size() - cs.size() - 7);
                        bool all_digits = !mid.empty() &&
                            std::all_of(mid.begin(), mid.end(), ::isdigit);
                        if (all_digits) {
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

            conv_w.clear();
            conv_b.clear();
            prelu_a.clear();

            for (size_t i = 0; i < sorted_idx.size(); ++i) {
                int bi = sorted_idx[i];
                mx::array w = raw.at(prefix + std::to_string(bi) + ".weight");
                if (is_oihw) {
                    w = mx::transpose(w, {0, 2, 3, 1});
                }
                conv_w.push_back(mx::astype(w, mx::float16));

                std::string bk = prefix + std::to_string(bi) + ".bias";
                if (raw.count(bk)) {
                    conv_b.push_back(mx::astype(raw.at(bk), mx::float16));
                } else {
                    conv_b.push_back(mx::zeros({w.shape(0)}, mx::float16));
                }

                if (i + 1 < sorted_idx.size()) {
                    std::string pk = prefix + std::to_string(bi + 1) + ".weight";
                    if (raw.count(pk)) {
                        prelu_a.push_back(mx::astype(raw.at(pk), mx::float16));
                    } else {
                        prelu_a.push_back(mx::full({w.shape(0)}, 0.25f, mx::float16));
                    }
                }
            }

            mx::eval(conv_w);
            mx::eval(conv_b);
            mx::eval(prelu_a);

            // Compile the entire 34-layer Real-ESRGAN graph with MLX Metal fusion!
            auto weights_w = conv_w;
            auto weights_b = conv_b;
            auto alphas = prelu_a;
            int r = upscale;

            compiled_fn = mx::compile(
                [weights_w, weights_b, alphas, r](const std::vector<mx::array>& inputs) -> std::vector<mx::array> {
                    mx::array x = inputs[0]; // [B, H, W, 3] float16
                    mx::array out = x;
                    mx::array zero = mx::array(0.0f, mx::float16);
                    mx::array one = mx::array(1.0f, mx::float16);

                    for (size_t i = 0; i + 1 < weights_w.size(); ++i) {
                        out = mx::conv2d(out, weights_w[i], {1, 1}, {1, 1}) + weights_b[i];
                        out = mx::maximum(out, zero) + alphas[i] * mx::minimum(out, zero);
                    }
                    out = mx::conv2d(out, weights_w.back(), {1, 1}, {1, 1}) + weights_b.back();

                    // PixelShuffle: [B, H, W, 3*r*r] -> [B, H*r, W*r, 3]
                    int B = out.shape(0);
                    int H = out.shape(1);
                    int W = out.shape(2);
                    out = mx::reshape(out, {B, H, W, 3, r, r});
                    out = mx::transpose(out, {0, 1, 4, 2, 5, 3});
                    out = mx::reshape(out, {B, H * r, W * r, 3});

                    // Nearest/repeat base skip residual (super fast on GPU; exact bicubic happens in Metal fused shader)
                    // Wait: Real-ESRGAN-general-x4v3 residual skip is nearest/bilinear:
                    // using repeat along H and W is fast and clean for small residual, or bilinear:
                    mx::array base = mx::reshape(x, {B, H, 1, W, 1, 3});
                    base = mx::broadcast_to(base, {B, H, r, W, r, 3});
                    base = mx::reshape(base, {B, H * r, W * r, 3});

                    out = mx::clip(out + base, zero, one);
                    return {out};
                },
                /*shapeless=*/false
            );

            loaded = true;
            return true;
        } catch (...) {
            loaded = false;
            return false;
        }
    }

    mx::array forward_batch(const mx::array& batch_fp16, int tile_size) {
        int B = batch_fp16.shape(0);
        int H = batch_fp16.shape(1);
        int W = batch_fp16.shape(2);

        if (H <= tile_size && W <= tile_size) {
            return compiled_fn({batch_fp16})[0];
        }

        // Overlap-tiled batched inference for 4K/6K inputs so GPU memory stays bounded
        int overlap = 24;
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

        // Assemble via CPU-side tile buffer in unified memory (only for >tile_size inputs)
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

                int th = pred.shape(1);
                int tw = pred.shape(2);
                const float* src_p = pred.data<float>();
                int oy0 = y0 * upscale;
                int ox0 = x0 * upscale;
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

// Fast scene-change check on subsampled FP16 frame in unified memory (<0.05ms)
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

// Fast highlight anchor estimate on subsampled FP16 frame (<0.05ms, zero GPU sync!)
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
};

// Global live telemetry & interactive cancel/pause controls for Desktop Resource Monitor
std::atomic<bool> g_cancel_requested{false};
std::atomic<bool> g_pause_requested{false};
std::atomic<bool> g_is_exporting{false};
std::atomic<uint32_t> g_frames_done{0};
std::atomic<uint32_t> g_frames_total{0};
std::atomic<double> g_current_fps{0.0};

} // namespace

// ============================================================================
// Public C ABI Implementation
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
    mx::clear_cache();
    mx::reset_peak_memory();
}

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

    @autoreleasepool {
        // 1. Initialize Metal device & compile MSL shaders at runtime (no Xcode needed)
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return fail("No Metal GPU device available");
        id<MTLCommandQueue> cmdQueue = [device newCommandQueue];

        NSError* nsErr = nil;
        NSString* shaderPath = [NSString stringWithUTF8String:params->shader_path];
        NSString* shaderSrc = [NSString stringWithContentsOfFile:shaderPath
                                                        encoding:NSUTF8StringEncoding
                                                           error:&nsErr];
        if (!shaderSrc) {
            return fail(std::string("Failed to read Metal shader: ") +
                        (nsErr ? nsErr.localizedDescription.UTF8String : "unknown"));
        }

        MTLCompileOptions* compileOpts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            compileOpts.mathMode = MTLMathModeFast;
        }
        id<MTLLibrary> lib = [device newLibraryWithSource:shaderSrc options:compileOpts error:&nsErr];
        if (!lib) {
            return fail(std::string("Metal shader compile failed: ") +
                        (nsErr ? nsErr.localizedDescription.UTF8String : "unknown"));
        }

        auto makePSO = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return nil;
            return [device newComputePipelineStateWithFunction:fn error:&nsErr];
        };

        id<MTLComputePipelineState> psoExtract = makePSO(@"bgra_tex_to_fp16_rgb");
        id<MTLComputePipelineState> psoVfi = makePSO(@"vfi_lk_interpolate");
        id<MTLComputePipelineState> psoFusedPost = makePSO(@"fused_resize_itm_log_yuv10");
        if (!psoExtract || !psoVfi || !psoFusedPost) {
            return fail("Failed to create Metal compute pipeline states");
        }

        CVMetalTextureCacheRef texCache = nullptr;
        if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, device, nullptr, &texCache) != kCVReturnSuccess) {
            return fail("CVMetalTextureCacheCreate failed");
        }

        // 2. Load MLX Real-ESRGAN weights (if requested & available)
        SRVGGNetCompact vsrNet;
        bool useEsrgan = false;
        if (params->use_realesrgan && params->weights_path && params->weights_path[0] != '\0') {
            useEsrgan = vsrNet.load(params->weights_path);
        }
        std::snprintf(out_result->vsr_used, sizeof(out_result->vsr_used), "%s",
                      useEsrgan ? "realesrgan-x4-mlx-cpp (compiled+batched)" : "metal-catmull-rom-detail");

        // 3. Open input asset with AVAssetReader (VideoToolbox hardware decode + native audio passthrough)
        NSURL* inUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:params->input_path]];
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:inUrl options:nil];

        NSArray<AVAssetTrack*>* videoTracks = [asset tracksWithMediaType:AVMediaTypeVideo];
        if (videoTracks.count == 0) {
            CFRelease(texCache);
            return fail("No video track found in input file");
        }
        AVAssetTrack* videoTrack = videoTracks.firstObject;
        NSArray<AVAssetTrack*>* audioTracks = [asset tracksWithMediaType:AVMediaTypeAudio];
        AVAssetTrack* audioTrack = audioTracks.count > 0 ? audioTracks.firstObject : nil;

        CGSize natSize = videoTrack.naturalSize;
        CGAffineTransform prefTx = videoTrack.preferredTransform;
        CGRect transformed = CGRectApplyAffineTransform(CGRectMake(0, 0, natSize.width, natSize.height), prefTx);
        uint32_t srcW = uint32_t(std::round(std::fabs(transformed.size.width)));
        uint32_t srcH = uint32_t(std::round(std::fabs(transformed.size.height)));
        if (srcW == 0 || srcH == 0) {
            srcW = uint32_t(natSize.width);
            srcH = uint32_t(natSize.height);
        }
        double srcFps = videoTrack.nominalFrameRate > 0 ? double(videoTrack.nominalFrameRate) : 30.0;
        double durationSec = CMTimeGetSeconds(asset.duration);
        double targetFps = (params->target_fps > 0.5) ? std::clamp(params->target_fps, 1.0, 240.0) : srcFps;
        bool needVfi = std::fabs(targetFps - srcFps) > 0.25;
        uint32_t expectedOutFrames = std::max(1u, uint32_t(std::round(durationSec * targetFps)));
        g_frames_total.store(expectedOutFrames);

        std::snprintf(out_result->vfi_used, sizeof(out_result->vfi_used), "%s",
                      needVfi ? "metal-lk-flow (arbitrary-fps zero-copy)" : "passthrough (source fps)");

        AVAssetReader* reader = [AVAssetReader assetReaderWithAsset:asset error:&nsErr];
        if (!reader) {
            CFRelease(texCache);
            return fail(std::string("AVAssetReader init failed: ") + nsErr.localizedDescription.UTF8String);
        }

        // Request IOSurface-backed BGRA8 CVPixelBuffer for zero-copy Metal Texture binding
        NSDictionary* decSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        AVAssetReaderTrackOutput* videoOut =
            [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:videoTrack outputSettings:decSettings];
        videoOut.alwaysCopiesSampleData = NO;
        [reader addOutput:videoOut];

        AVAssetReaderTrackOutput* audioOut = nil;
        if (audioTrack) {
            // nil settings = compressed passthrough (zero re-encoding!)
            audioOut = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:audioTrack outputSettings:nil];
            audioOut.alwaysCopiesSampleData = NO;
            [reader addOutput:audioOut];
        }

        // 4. Configure AVAssetWriter (Zero-Copy VideoToolbox 10-bit HEVC Main10 / ProRes + NCLC Color Tags)
        NSURL* outUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:params->output_path]];
        [[NSFileManager defaultManager] removeItemAtURL:outUrl error:nil];

        AVAssetWriter* writer = [AVAssetWriter assetWriterWithURL:outUrl
                                                         fileType:AVFileTypeQuickTimeMovie
                                                            error:&nsErr];
        if (!writer) {
            CFRelease(texCache);
            return fail(std::string("AVAssetWriter init failed: ") + nsErr.localizedDescription.UTF8String);
        }

        bool isWide = (params->color_space != 3);
        NSDictionary* colorProps = isWide
            ? @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_Linear,
              }
            : @{
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
              };

        NSMutableDictionary* writerSettings = [NSMutableDictionary dictionary];
        writerSettings[AVVideoWidthKey] = @(params->target_width);
        writerSettings[AVVideoHeightKey] = @(params->target_height);
        writerSettings[AVVideoColorPropertiesKey] = colorProps;

        OSType outPixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange; // p010le (10-bit 4:2:0)
        uint32_t chromaSubY = 2;

        if (params->codec == 0) {
            // Ultra-compact 10-bit Hardware HEVC Main10
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeHEVC;
            double qNorm = std::clamp(double(params->quality) / 100.0, 0.05, 1.0);
            writerSettings[AVVideoCompressionPropertiesKey] = @{
                AVVideoProfileLevelKey: (id)kVTProfileLevel_HEVC_Main10_AutoLevel,
                AVVideoQualityKey: @(qNorm),
                AVVideoExpectedSourceFrameRateKey: @(targetFps),
                AVVideoAllowFrameReorderingKey: @YES,
            };
        } else if (params->codec == 1) {
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeAppleProRes422LT;
            outPixFmt = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange; // p210le (10-bit 4:2:2)
            chromaSubY = 1;
        } else {
            writerSettings[AVVideoCodecKey] = AVVideoCodecTypeAppleProRes422HQ;
            outPixFmt = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange; // p210le (10-bit 4:2:2)
            chromaSubY = 1;
        }

        AVAssetWriterInput* videoIn = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                                         outputSettings:writerSettings];
        videoIn.expectsMediaDataInRealTime = NO;

        NSDictionary* pbAttrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(outPixFmt),
            (id)kCVPixelBufferWidthKey: @(params->target_width),
            (id)kCVPixelBufferHeightKey: @(params->target_height),
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:videoIn
                                                                             sourcePixelBufferAttributes:pbAttrs];
        [writer addInput:videoIn];

        AVAssetWriterInput* audioIn = nil;
        if (audioTrack) {
            CMFormatDescriptionRef fmt = (__bridge CMFormatDescriptionRef)audioTrack.formatDescriptions.firstObject;
            audioIn = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                         outputSettings:nil
                                                       sourceFormatHint:fmt];
            audioIn.expectsMediaDataInRealTime = NO;
            [writer addInput:audioIn];
        }

        if (![reader startReading]) {
            CFRelease(texCache);
            return fail(std::string("AVAssetReader startReading failed: ") +
                        (reader.error ? reader.error.localizedDescription.UTF8String : "unknown"));
        }
        if (![writer startWriting]) {
            CFRelease(texCache);
            return fail(std::string("AVAssetWriter startWriting failed: ") +
                        (writer.error ? writer.error.localizedDescription.UTF8String : "unknown"));
        }
        [writer startSessionAtSourceTime:kCMTimeZero];

        // 5. Async 3-Stage Zero-Copy Pipeline
        //    Stage A (Decode + Metal Extract + Metal VFI Thread) -> Bounded Batch Queue (2 slots)
        //    Stage B (MLX Compiled Batched VSR + Fused Metal ITM/Log/P010 -> VideoToolbox IOSurface)
        uint32_t batchSize = std::clamp(params->batch_size, 1u, 8u);
        size_t frameElems = size_t(srcW) * size_t(srcH) * 3;
        size_t frameBytes = frameElems * sizeof(__fp16);
        size_t batchBytes = frameBytes * batchSize;

        // Pre-allocate recycled unified-memory MTLBuffers (zero malloc churn during video processing!)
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

        // Audio passthrough thread (zero re-encoding, parallel to video)
        std::thread audioThread;
        if (audioOut && audioIn) {
            audioThread = std::thread([&]() {
                @autoreleasepool {
                    while (!hasError.load()) {
                        CMSampleBufferRef sbuf = [audioOut copyNextSampleBuffer];
                        if (!sbuf) break;
                        while (!audioIn.readyForMoreMediaData && !hasError.load()) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        if (!hasError.load()) {
                            [audioIn appendSampleBuffer:sbuf];
                        }
                        CFRelease(sbuf);
                    }
                    [audioIn markAsFinished];
                }
            });
        }

        // Decode + Metal Extract + Metal VFI Producer Thread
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
                    qCv.wait(lk, [&]() { return !freePool.empty() || hasError.load(); });
                    if (hasError.load()) return nil;
                    id<MTLBuffer> b = freePool.back();
                    freePool.pop_back();
                    return b;
                };

                WorkBatch curBatch;
                curBatch.inBuf = acquireBatchBuf();

                auto flushBatch = [&]() {
                    if (curBatch.count == 0) return;
                    {
                        std::lock_guard<std::mutex> lk(qMtx);
                        readyQueue.push_back(std::move(curBatch));
                    }
                    qCv.notify_all();
                    curBatch = WorkBatch{};
                    curBatch.inBuf = acquireBatchBuf();
                };

                auto pushFrameToBatch = [&](id<MTLBuffer> srcSingleBuf, CMTime pts, bool cut) {
                    if (!curBatch.inBuf || hasError.load()) return;
                    const __fp16* ptr = static_cast<const __fp16*>(srcSingleBuf.contents);
                    float curHi = estimate_highlight_anchor_fp16(ptr, srcW, srcH);
                    if (cut || !emaInit) {
                        emaHi = curHi;
                        emaInit = true;
                    } else {
                        emaHi = 0.85f * emaHi + 0.15f * curHi;
                    }
                    // Copy single FP16 frame into batch slot (unified memory memcpy, <0.15ms @ 480p)
                    std::memcpy(
                        static_cast<char*>(curBatch.inBuf.contents) + curBatch.count * frameBytes,
                        srcSingleBuf.contents,
                        frameBytes
                    );
                    curBatch.pts.push_back(pts);
                    curBatch.ema_hi.push_back(emaHi);
                    curBatch.frame_idx.push_back(globalOutIdx++);
                    curBatch.count++;
                    if (curBatch.count >= batchSize) {
                        flushBatch();
                    }
                };

                id<MTLBuffer> vfiTempBuf = needVfi
                    ? [device newBufferWithLength:frameBytes options:MTLResourceStorageModeShared]
                    : nil;

                double nextOutTime = 0.0;
                double outDt = 1.0 / targetFps;
                bool outTimeInitialized = false;

                while (!hasError.load() && !g_cancel_requested.load()) {
                    while (g_pause_requested.load() && !g_cancel_requested.load() && !hasError.load()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    }
                    if (g_cancel_requested.load() || hasError.load()) break;

                    CMSampleBufferRef sample = [videoOut copyNextSampleBuffer];
                    if (!sample) break;
                    CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sample);
                    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sample);
                    if (!imgBuf) {
                        CFRelease(sample);
                        continue;
                    }

                    // Zero-copy CVPixelBuffer (IOSurface) -> MTLTexture
                    CVMetalTextureRef cvTex = nullptr;
                    CVReturn cvRet = CVMetalTextureCacheCreateTextureFromImage(
                        kCFAllocatorDefault, texCache, imgBuf, nullptr,
                        MTLPixelFormatBGRA8Unorm, srcW, srcH, 0, &cvTex
                    );
                    if (cvRet != kCVReturnSuccess || !cvTex) {
                        CFRelease(sample);
                        hasError = true;
                        threadError = "CVMetalTextureCacheCreateTextureFromImage failed on decode";
                        break;
                    }
                    id<MTLTexture> inTex = CVMetalTextureGetTexture(cvTex);

                    // Metal Kernel 1: IOSurface BGRA8 -> Shared FP16 RGB Buffer
                    id<MTLCommandBuffer> cb = [cmdQueue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoExtract];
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
                        if (!outTimeInitialized) {
                            nextOutTime = tCur;
                            outTimeInitialized = true;
                        }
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
                            static_cast<const __fp16*>(curFrameBuf.contents),
                            srcW, srcH
                        );

                        if (!needVfi) {
                            pushFrameToBatch(curFrameBuf, pts, cut);
                        } else {
                            double tPrev = CMTimeGetSeconds(prevPts);
                            double span = (tCur > tPrev + 1e-6) ? (tCur - tPrev) : (1.0 / srcFps);
                            bool firstCutEmitted = false;

                            while (nextOutTime <= tCur + 1e-4 && !g_cancel_requested.load() && !hasError.load()) {
                                float alpha = float(std::clamp((nextOutTime - tPrev) / span, 0.0, 1.0));
                                CMTime outPts = CMTimeMakeWithSeconds(nextOutTime, 60000);
                                bool isCutFrame = cut && !firstCutEmitted;

                                if (alpha <= 0.02f) {
                                    pushFrameToBatch(prevFrameBuf, outPts, isCutFrame);
                                } else if (alpha >= 0.98f) {
                                    pushFrameToBatch(curFrameBuf, outPts, isCutFrame);
                                } else if (cut) {
                                    pushFrameToBatch(alpha < 0.5f ? prevFrameBuf : curFrameBuf, outPts, isCutFrame);
                                } else {
                                    // Metal Kernel 2: GPU Arbitrary-Timestep Optical Flow VFI
                                    id<MTLCommandBuffer> vcb = [cmdQueue commandBuffer];
                                    id<MTLComputeCommandEncoder> venc = [vcb computeCommandEncoder];
                                    [venc setComputePipelineState:psoVfi];
                                    [venc setBuffer:prevFrameBuf offset:0 atIndex:0];
                                    [venc setBuffer:curFrameBuf offset:0 atIndex:1];
                                    [venc setBuffer:vfiTempBuf offset:0 atIndex:2];
                                    VfiParams vp{srcW, srcH, alpha, 0};
                                    [venc setBytes:&vp length:sizeof(vp) atIndex:3];
                                    [venc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                                    [venc endEncoding];
                                    [vcb commit];
                                    [vcb waitUntilCompleted];
                                    pushFrameToBatch(vfiTempBuf, outPts, false);
                                }
                                if (isCutFrame) firstCutEmitted = true;
                                nextOutTime += outDt;
                            }
                        }

                        std::swap(prevFrameBuf, curFrameBuf);
                        prevPts = pts;
                    }
                }

                // Trailing pad frames to match exact asset duration when needVfi
                if (hasPrev && needVfi && !hasError.load() && !g_cancel_requested.load()) {
                    while (nextOutTime < durationSec - 0.5 * outDt && !g_cancel_requested.load()) {
                        pushFrameToBatch(prevFrameBuf, CMTimeMakeWithSeconds(nextOutTime, 60000), false);
                        nextOutTime += outDt;
                    }
                }

                flushBatch();
                if (curBatch.inBuf) {
                    std::lock_guard<std::mutex> lk(qMtx);
                    freePool.push_back(curBatch.inBuf);
                }
                {
                    std::lock_guard<std::mutex> lk(qMtx);
                    decodeDone = true;
                }
                qCv.notify_all();
            }
        });

        // 6. Consumer (Main GPU Thread): Batched MLX VSR + Zero-Copy Fused Metal ITM/Log/P010 -> VideoToolbox
        uint32_t framesOutCount = 0;
        double peakMlxMb = 0.0;
        auto lastReport = std::chrono::steady_clock::now();

        // Reusable staging buffer only used if an MLX buffer isn't page-aligned for NoCopy
        id<MTLBuffer> fallbackPostBuf = nil;

        while (!hasError.load()) {
            WorkBatch batch;
            {
                std::unique_lock<std::mutex> lk(qMtx);
                qCv.wait(lk, [&]() { return !readyQueue.empty() || decodeDone || hasError.load(); });
                if (readyQueue.empty()) {
                    if (decodeDone || hasError.load()) break;
                    continue;
                }
                batch = std::move(readyQueue.front());
                readyQueue.pop_front();
            }

            uint32_t vsrW = srcW;
            uint32_t vsrH = srcH;
            id<MTLBuffer> postSrcBuf = batch.inBuf;
            std::unique_ptr<mx::array> mlxHold;
            float fastDetail = 0.0f;

            if (useEsrgan) {
                // Zero-copy wrap Shared MTLBuffer into MLX array [B, H, W, 3] FP16!
                id<MTLBuffer> keepRef = batch.inBuf;
                mx::array inArr(
                    keepRef.contents,
                    {int(batch.count), int(srcH), int(srcW), 3},
                    mx::float16,
                    [](void*) {} // Lifetime managed by keepRef in this scope
                );
                mx::array srOut = vsrNet.forward_batch(inArr, int(params->tile_size));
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
                    // 100% Zero-Copy wrap MLX Unified Memory directly as MTLBuffer!
                    postSrcBuf = [device newBufferWithBytesNoCopy:rawPtr
                                                           length:totalBytes
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
                } else {
                    if (!fallbackPostBuf || fallbackPostBuf.length < totalBytes) {
                        fallbackPostBuf = [device newBufferWithLength:totalBytes
                                                              options:MTLResourceStorageModeShared];
                    }
                    std::memcpy(fallbackPostBuf.contents, rawPtr, totalBytes);
                    postSrcBuf = fallbackPostBuf;
                }
            } else {
                double ratio = std::max(double(params->target_height) / double(std::max(1u, srcH)), 1.0);
                fastDetail = float(std::min(0.55, 0.22 * std::log2(ratio + 1.0)));
            }

            // Dispatch Fused Metal Kernel (Resize + Deband + ITM + Log + Grain + Dither + P010/P210)
            // directly into AVAssetWriterInputPixelBufferAdaptor's recycled IOSurface CVPixelBuffer!
            size_t vsrFrameElems = size_t(vsrW) * size_t(vsrH) * 3;
            uint32_t uvW = params->target_width / 2;
            uint32_t uvH = params->target_height / chromaSubY;
            MTLSize tg = MTLSizeMake(16, 16, 1);
            MTLSize grid = MTLSizeMake((uvW + 15) / 16, (uvH + 15) / 16, 1);

            for (uint32_t b = 0; b < batch.count; ++b) {
                while (!videoIn.readyForMoreMediaData && !hasError.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (hasError.load()) break;

                CVPixelBufferRef outPb = nullptr;
                CVReturn poolRet = CVPixelBufferPoolCreatePixelBuffer(
                    kCFAllocatorDefault, adaptor.pixelBufferPool, &outPb
                );
                if (poolRet != kCVReturnSuccess || !outPb) {
                    hasError = true;
                    threadError = "CVPixelBufferPoolCreatePixelBuffer failed";
                    break;
                }

                // Zero-copy bind both Y (r16Unorm) and UV (rg16Unorm) planes of the output IOSurface!
                CVMetalTextureRef cvYTex = nullptr;
                CVMetalTextureRef cvUvTex = nullptr;
                CVReturn rY = CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, texCache, outPb, nullptr,
                    MTLPixelFormatR16Unorm, params->target_width, params->target_height, 0, &cvYTex
                );
                CVReturn rUV = CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, texCache, outPb, nullptr,
                    MTLPixelFormatRG16Unorm, uvW, uvH, 1, &cvUvTex
                );
                if (rY != kCVReturnSuccess || rUV != kCVReturnSuccess || !cvYTex || !cvUvTex) {
                    if (cvYTex) CFRelease(cvYTex);
                    if (cvUvTex) CFRelease(cvUvTex);
                    CVPixelBufferRelease(outPb);
                    hasError = true;
                    threadError = "CVMetalTextureCacheCreateTextureFromImage failed on output P010/P210 planes";
                    break;
                }

                id<MTLTexture> yTex = CVMetalTextureGetTexture(cvYTex);
                id<MTLTexture> uvTex = CVMetalTextureGetTexture(cvUvTex);

                FusedPostParams fp{};
                fp.src_w = vsrW;
                fp.src_h = vsrH;
                fp.dst_w = params->target_width;
                fp.dst_h = params->target_height;
                fp.batch_offset_elems = uint32_t(size_t(b) * vsrFrameElems);
                fp.color_space = params->color_space;
                fp.itm_strength = params->itm_strength;
                fp.ema_hi = batch.ema_hi[b];
                fp.grain = params->grain;
                fp.fast_detail = fastDetail;
                fp.frame_seed = batch.frame_idx[b];
                fp.chroma_sub_y = chromaSubY;

                id<MTLCommandBuffer> pcb = [cmdQueue commandBuffer];
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                [penc setComputePipelineState:psoFusedPost];
                [penc setBuffer:postSrcBuf offset:0 atIndex:0];
                [penc setBytes:&fp length:sizeof(fp) atIndex:1];
                [penc setTexture:yTex atIndex:0];
                [penc setTexture:uvTex atIndex:1];
                [penc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [penc endEncoding];
                [pcb commit];
                [pcb waitUntilCompleted];

                CFRelease(cvYTex);
                CFRelease(cvUvTex);

                // Hand IOSurface-backed 10-bit CVPixelBuffer directly to VideoToolbox hardware encoder!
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
                double sinceReport = std::chrono::duration<double>(now - lastReport).count();
                if (progress_cb && (sinceReport >= 0.12 || framesOutCount == 1)) {
                    double activeMb = double(mx::get_active_memory()) / (1024.0 * 1024.0);
                    progress_cb(framesOutCount, expectedOutFrames, curFpsVal, activeMb, user_data);
                    lastReport = now;
                }
            }

            mlxHold.reset();
            // Return input MTLBuffer to free pool for Decode thread
            {
                std::lock_guard<std::mutex> lk(qMtx);
                freePool.push_back(batch.inBuf);
            }
            qCv.notify_all();
            if (g_cancel_requested.load()) break;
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
            [writer finishWritingWithCompletionHandler:^{
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        }

        CVMetalTextureCacheFlush(texCache, 0);
        CFRelease(texCache);
        mx::clear_cache();
        g_is_exporting.store(false);
        g_pause_requested.store(false);
        g_current_fps.store(0.0);

        if (wasCancelled) {
            out_result->cancelled = 1;
            out_result->frames_out = framesOutCount;
            return 0;
        }
        if (hasError.load()) {
            return fail(threadError);
        }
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
