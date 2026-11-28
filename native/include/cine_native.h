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
// 4 = rec709     (Enhanced Rec.709 SDR)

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
    const char* weights_path;      // Nullable: path to Real-ESRGAN safetensors (SRVGGNetCompact or RRDBNet)
    const char* shader_path;       // Path to cine_kernels.metal
    uint32_t target_width;
    uint32_t target_height;
    double target_fps;             // <= 0.0 keeps source fps; > 0.0 interpolates to exact target fps
    int32_t color_space;           // 0=hdr10-pq, 1=hdr-hlg, 2=apple-log, 3=davinci-wg, 4=rec709
    float itm_strength;            // 0.0 .. 1.0 (SDR -> HDR headroom & local contrast strength)
    float grain;                   // 0.0 .. 1.0
    int32_t codec;                 // 0=hevc-10bit, 1=prores-lt, 2=prores-hq
    uint32_t quality;              // 1 .. 100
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
    char error_msg[512];
} CineEnhanceResult;

typedef struct {
    const char* input_path;
    const char* weights_path;      // Nullable
    const char* shader_path;
    double time_sec;
    uint32_t preview_max_width;    // e.g., 1280 for crisp 200% zoom inspection
    int32_t color_space;           // 0=hdr10-pq, 1=hdr-hlg, 2=apple-log, 3=davinci-wg, 4=rec709
    int32_t view_mode;             // 0=raw (Log curve), 1=lut (Display tone-mapped HDR/Log preview)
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
    char vsr_used[64];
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

int32_t cine_native_get_info(const char* weights_path, CineNativeInfo* out_info);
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
