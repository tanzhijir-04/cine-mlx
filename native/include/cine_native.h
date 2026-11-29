#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Color space IDs shared between Rust / UI / C++ / Metal
// 0 = hdr10-pq   (True 10-bit Rec.2020 SMPTE ST.2084 PQ, 1000 nits)
// 1 = hdr-hlg    (True 10-bit Rec.2020 ITU-R BT.2100 HLG)
// 2 = apple-log  (10-bit Rec.2020 Apple Log)
// 3 = davinci-wg (10-bit DaVinci Wide Gamut + DaVinci Intermediate)
// 4 = rec709     (Rec.709 SDR passthrough / display)
//
// ITM (Inverse Tone Mapping) engine modes:
// 0 = Metal spatial illumination heuristic (fastest)
// 1 = GMNet (ICLR 2025) MLX BF16 fast mode (1/4 scale Gain Map + edge-aware upsample)
// 2 = GMNet (ICLR 2025) MLX BF16 fine mode (1/2 scale Gain Map + edge-aware upsample)
//
// Codec IDs:
// 0 = HEVC 10-bit (H.265 Main10 hardware)
// 1 = Apple ProRes 422 LT (10-bit 4:2:2)
// 2 = Apple ProRes 422 HQ (10-bit 4:2:2)
// 3 = Apple ProRes 422    (10-bit 4:2:2)
// 4 = H.264 8-bit         (AVC High hardware)

typedef struct {
    char mlx_version[64];
    char gpu_name[128];
    double unified_memory_gb;
    int32_t metal_ok;
    int32_t realesrgan_available;
} CineNativeInfo;

typedef struct {
    double mlx_active_mb;
    double mlx_peak_mb;
    double mlx_cache_mb;
    double gpu_working_set_gb;
    double current_fps;
    uint32_t frames_done;
    uint32_t frames_total;
    int32_t is_exporting;
    int32_t is_paused;
    char gpu_name[128];
    char mlx_version[64];
} CineLiveStats;

typedef struct {
    const char* input_path;
    const char* output_path;
    const char* weights_path;      // Nullable: Real-ESRGAN safetensors (SRVGGNetCompact or RRDBNet)
    const char* itm_weights_path;  // Nullable: GMNet BF16/FP32 safetensors
    const char* shader_path;       // Path to cine_kernels.metal
    uint32_t target_width;
    uint32_t target_height;
    double target_fps;             // <= 0.0 keeps source fps; > 0.0 interpolates when enable_vfi == 1
    int32_t enable_vsr;            // 0=off (source res passthrough), 1=on
    int32_t enable_vfi;            // 0=off (source fps passthrough), 1=on
    int32_t enable_color;          // 0=off (untouched Rec.709), 1=on (HDR / Log pipeline)
    int32_t color_space;           // 0=hdr10-pq, 1=hdr-hlg, 2=apple-log, 3=davinci-wg, 4=rec709
    int32_t itm_mode;              // 0=metal-spatial, 1=gmnet-fast(1/4), 2=gmnet-fine(1/2)
    float itm_peak_mult;           // 5.0 (realworld 1015-nit) or 8.0 (cinema 800-nit)
    float itm_strength;            // 0.0 .. 1.0
    float grain;                   // 0.0 .. 1.0
    int32_t container;             // 0=.mov (QuickTime), 1=.mp4 (MPEG-4)
    int32_t codec;                 // 0=hevc-10bit, 1=prores-lt, 2=prores-hq, 3=prores-422, 4=h264
    int32_t chroma_422;            // 0=4:2:0, 1=4:2:2 (auto-forced for ProRes, optional for HEVC 10-bit)
    uint32_t quality;              // 1 .. 100 (used when bitrate_kbps == 0)
    uint32_t bitrate_kbps;         // 0=auto quality mode; >0=explicit average bitrate in kbps
    uint32_t keyframe_interval;    // 0=auto; >0=max keyframe interval in frames
    int32_t audio_mode;            // 0=passthrough, 1=aac-320k, 2=none (mute)
    int32_t use_realesrgan;        // 1=use MLX Real-ESRGAN if weights exist, 0=fast Metal
    uint32_t batch_size;           // Micro-batch size for MLX GPU
    uint32_t tile_size;            // Max tile size for Real-ESRGAN
} CineEnhanceParams;

typedef struct {
    uint32_t frames_in;
    uint32_t frames_out;
    double elapsed_sec;
    double avg_fps;
    double peak_mlx_mem_mb;
    int32_t cancelled;
    char vsr_used[64];
    char vfi_used[64];
    char itm_used[64];
    char error_msg[512];
} CineEnhanceResult;

typedef struct {
    const char* input_path;
    const char* weights_path;      // Nullable: VSR weights
    const char* itm_weights_path;  // Nullable: GMNet ITM weights
    const char* shader_path;
    double time_sec;
    uint32_t preview_max_width;
    int32_t enable_vsr;            // 0=off, 1=on
    int32_t enable_color;          // 0=off (Rec.709 passthrough), 1=on
    int32_t color_space;           // 0=hdr10-pq, 1=hdr-hlg, 2=apple-log, 3=davinci-wg, 4=rec709
    int32_t view_mode;             // 0=raw (Log curve), 1=lut (Display tone-mapped HDR/Log preview)
    int32_t itm_mode;              // 0=metal-spatial, 1=gmnet-fast(1/4), 2=gmnet-fine(1/2)
    float itm_peak_mult;           // 5.0 or 8.0
    float itm_strength;            // 0.0 .. 1.0
    float grain;                   // 0.0 .. 1.0
    int32_t use_realesrgan;        // 1=use MLX neural VSR, 0=fast Metal
} CinePreviewParams;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t sr_width;
    uint32_t sr_height;
    double elapsed_ms;
    int32_t cache_hit;
    float ai_peak_ev;              // Peak highlight expansion in EV stops predicted by GMNet
    char vsr_used[64];
    char itm_used[64];
    char error_msg[512];
    uint8_t* rgba_before;          // Allocated by C++, freed via cine_native_free_preview
    uint8_t* rgba_after;           // Allocated by C++, freed via cine_native_free_preview
    size_t rgba_bytes;
} CinePreviewResult;

typedef void (*CineProgressCb)(
    uint32_t frames_out,
    uint32_t expected_frames,
    double proc_fps,
    double mlx_mem_mb,
    void* user_data
);

typedef struct {
    uint32_t width;
    uint32_t height;
    double fps;
    double duration;
    int32_t has_audio;
    char codec_name[32];
    char pix_fmt[32];
    char error_msg[512];
} CineMediaProbe;

int32_t cine_native_get_info(const char* weights_path, CineNativeInfo* out_info);
int32_t cine_native_probe_media(const char* input_path, CineMediaProbe* out_probe);
int32_t cine_native_get_live_stats(CineLiveStats* out_stats);
void cine_native_request_cancel(void);
void cine_native_set_paused(int32_t paused);
void cine_native_clear_cache(void);
void cine_native_shutdown(void);

int32_t cine_native_enhance(
    const CineEnhanceParams* params,
    CineProgressCb progress_cb,
    void* user_data,
    CineEnhanceResult* out_result
);

int32_t cine_native_render_preview(
    const CinePreviewParams* params,
    CinePreviewResult* out_result
);

void cine_native_free_preview(CinePreviewResult* res);

#ifdef __cplusplus
}
#endif
