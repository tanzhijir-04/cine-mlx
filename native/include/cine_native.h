#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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
    const char* weights_path;      // Nullable: path to Real-ESRGAN safetensors
    const char* shader_path;       // Path to cine_kernels.metal
    uint32_t target_width;
    uint32_t target_height;
    double target_fps;             // <= 0.0 keeps source fps; > 0.0 interpolates to exact target fps (30/50/60/90/120/custom)
    int32_t color_space;           // 0=apple-log, 1=davinci-wg, 2=acescct, 3=rec709
    float itm_strength;            // 0.0 .. 1.0
    float grain;                   // 0.0 .. 1.0
    int32_t codec;                 // 0=hevc-10bit, 1=prores-lt, 2=prores-hq
    uint32_t quality;              // 1 .. 100 (mapped to VideoToolbox AVVideoQualityKey)
    int32_t use_realesrgan;        // 1=use MLX Real-ESRGAN if weights exist, 0=fast Metal/MLX
    uint32_t batch_size;           // Micro-batch size for MLX GPU (e.g., 4)
    uint32_t tile_size;            // Max tile size for Real-ESRGAN (e.g., 960)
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

int32_t cine_native_enhance(
    const CineEnhanceParams* params,
    CineProgressCb progress_cb,
    void* user_data,
    CineEnhanceResult* out_result
);

#ifdef __cplusplus
}
#endif
