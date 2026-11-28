use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use tauri::{AppHandle, Emitter};

#[repr(C)]
pub struct CineLiveStatsRaw {
    pub mlx_active_mb: f64,
    pub mlx_peak_mb: f64,
    pub mlx_cache_mb: f64,
    pub gpu_working_set_gb: f64,
    pub current_fps: f64,
    pub frames_done: u32,
    pub frames_total: u32,
    pub is_exporting: i32,
    pub is_paused: i32,
    pub gpu_name: [c_char; 128],
    pub mlx_version: [c_char; 64],
}

#[repr(C)]
struct CineEnhanceParams {
    input_path: *const c_char,
    output_path: *const c_char,
    weights_path: *const c_char,
    shader_path: *const c_char,
    target_width: u32,
    target_height: u32,
    target_fps: f64,
    color_space: i32,
    itm_strength: f32,
    grain: f32,
    codec: i32,
    quality: u32,
    use_realesrgan: i32,
    batch_size: u32,
    tile_size: u32,
}

#[repr(C)]
struct CineEnhanceResult {
    frames_in: u32,
    frames_out: u32,
    elapsed_sec: f64,
    avg_fps: f64,
    peak_mlx_mem_mb: f64,
    cancelled: i32,
    vsr_used: [c_char; 64],
    vfi_used: [c_char; 64],
    error_msg: [c_char; 512],
}

#[repr(C)]
struct CinePreviewParams {
    input_path: *const c_char,
    weights_path: *const c_char,
    shader_path: *const c_char,
    time_sec: f64,
    preview_max_width: u32,
    color_space: i32,
    view_mode: i32,
    itm_strength: f32,
    grain: f32,
    use_realesrgan: i32,
}

#[repr(C)]
struct CinePreviewResult {
    width: u32,
    height: u32,
    sr_width: u32,
    sr_height: u32,
    elapsed_ms: f64,
    cache_hit: i32,
    vsr_used: [c_char; 64],
    error_msg: [c_char; 512],
    rgba_before: *mut u8,
    rgba_after: *mut u8,
    rgba_bytes: usize,
}

type CineProgressCb = extern "C" fn(u32, u32, f64, f64, *mut c_void);

unsafe extern "C" {
    fn cine_native_get_live_stats(out_stats: *mut CineLiveStatsRaw) -> i32;
    fn cine_native_request_cancel();
    fn cine_native_set_paused(paused: i32);
    fn cine_native_clear_cache();
    fn cine_native_shutdown();
    fn cine_native_enhance(
        params: *const CineEnhanceParams,
        cb: Option<CineProgressCb>,
        user_data: *mut c_void,
        out_result: *mut CineEnhanceResult,
    ) -> i32;
    fn cine_native_render_preview(
        params: *const CinePreviewParams,
        out_result: *mut CinePreviewResult,
    ) -> i32;
    fn cine_native_free_preview(res: *mut CinePreviewResult);
}

pub fn cstr_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub fn color_space_to_id(cs: &str) -> i32 {
    match cs.to_lowercase().as_str() {
        "hdr10-pq" | "hdr10" | "pq" => 0,
        "hdr-hlg" | "hlg" => 1,
        "apple-log" => 2,
        "davinci-wg" | "dwg" => 3,
        _ => 4,
    }
}

pub fn get_live_gpu_stats() -> CineLiveStatsRaw {
    let mut raw = CineLiveStatsRaw {
        mlx_active_mb: 0.0,
        mlx_peak_mb: 0.0,
        mlx_cache_mb: 0.0,
        gpu_working_set_gb: 0.0,
        current_fps: 0.0,
        frames_done: 0,
        frames_total: 0,
        is_exporting: 0,
        is_paused: 0,
        gpu_name: [0; 128],
        mlx_version: [0; 64],
    };
    unsafe {
        let _ = cine_native_get_live_stats(&mut raw);
    }
    raw
}

pub fn request_cancel() {
    unsafe { cine_native_request_cancel() };
}

pub fn set_paused(paused: bool) {
    unsafe { cine_native_set_paused(if paused { 1 } else { 0 }) };
}

pub fn clear_cache() {
    unsafe { cine_native_clear_cache() };
}

pub fn shutdown_and_release_all() {
    unsafe { cine_native_shutdown() };
    let preview_dir = std::env::temp_dir().join("cine_upscale_preview");
    let _ = std::fs::remove_dir_all(preview_dir);
}

pub fn locate_shader_path() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    // 1. Self-contained macOS .app bundle: Cine-Upscale.app/Contents/Resources/cine_kernels.metal
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            candidates.push(macos_dir.join("../Resources/cine_kernels.metal"));
            candidates.push(macos_dir.join("cine_kernels.metal"));
        }
    }
    // 2. Development workspace fallback
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../native/shaders/cine_kernels.metal"),
    );
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("native/shaders/cine_kernels.metal"));
    }
    for c in candidates {
        if c.exists() {
            return Ok(c.canonicalize()?);
        }
    }
    bail!("找不到 Metal 着色器文件 cine_kernels.metal")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaMetadata {
    pub path: String,
    pub file_name: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    pub codec_name: String,
    pub pix_fmt: String,
    pub file_size_bytes: u64,
    pub has_audio: bool,
}

#[derive(Deserialize)]
struct FfprobeJson {
    streams: Vec<FfprobeStream>,
    format: FfprobeFormat,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    pix_fmt: Option<String>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
    size: Option<String>,
}

fn parse_frac(s: &str) -> Option<f64> {
    let mut parts = s.split('/');
    let n: f64 = parts.next()?.parse().ok()?;
    let d: f64 = parts.next().unwrap_or("1").parse().ok()?;
    if d > 0.0 && n > 0.0 { Some(n / d) } else { None }
}

pub fn probe_media_file(path: &Path) -> Result<MediaMetadata> {
    if !path.exists() {
        bail!("找不到该视频文件：{}", path.display());
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .context("无法读取视频信息，请确认文件完整")?;
    if !out.status.success() {
        bail!("无法打开该文件。暂不支持此视频编码，请转为 MP4 或 MOV 后重试");
    }
    let parsed: FfprobeJson = serde_json::from_slice(&out.stdout)?;
    let video = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("video"))
        .context("文件中没有找到视频轨道")?;
    let has_audio = parsed
        .streams
        .iter()
        .any(|s| s.codec_type.as_deref() == Some("audio"));

    let fps = video
        .avg_frame_rate
        .as_deref()
        .and_then(parse_frac)
        .or_else(|| video.r_frame_rate.as_deref().and_then(parse_frac))
        .unwrap_or(24.0);

    let duration = parsed
        .format
        .duration
        .as_deref()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| video.duration.as_deref().and_then(|s| s.parse::<f64>().ok()))
        .unwrap_or(0.0);

    let file_size_bytes = parsed
        .format
        .size
        .as_deref()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));

    let abs = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    Ok(MediaMetadata {
        path: abs.to_string_lossy().into_owned(),
        file_name: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "video.mov".to_string()),
        width: video.width.unwrap_or(1920),
        height: video.height.unwrap_or(1080),
        fps: (fps * 100.0).round() / 100.0,
        duration,
        codec_name: video.codec_name.clone().unwrap_or_else(|| "unknown".into()),
        pix_fmt: video.pix_fmt.clone().unwrap_or_else(|| "yuv420p".into()),
        file_size_bytes,
        has_audio,
    })
}

fn round_even(v: u32) -> u32 {
    let v = v.max(2);
    if v % 2 == 0 { v } else { v + 1 }
}

pub fn resolve_resolution(src_w: u32, src_h: u32, preset: &str) -> (u32, u32) {
    let aspect = src_w as f64 / src_h.max(1) as f64;
    let (tw, th) = match preset.to_lowercase().as_str() {
        "1080p" => (((1080.0 * aspect).round() as u32), 1080),
        "2k" => (((1440.0 * aspect).round() as u32), 1440),
        "4k" => (((2160.0 * aspect).round() as u32), 2160),
        "6k" => {
            if aspect >= 1.0 {
                (6144, (6144.0 / aspect).round() as u32)
            } else {
                ((6144.0 * aspect).round() as u32, 6144)
            }
        }
        _ => (src_w, src_h),
    };
    let th = round_even(th);
    let mut tw = round_even(tw);
    match th {
        1080 if (1916..=1924).contains(&tw) => tw = 1920,
        1440 if (2556..=2564).contains(&tw) => tw = 2560,
        2160 if (3836..=3844).contains(&tw) => tw = 3840,
        _ => {}
    }
    (tw, th)
}

// Ultra-fast uncompressed top-down 32-bit BGRA BMP writer (~1ms, natively decoded by WebKit!)
fn write_topdown_bmp(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let pixel_bytes = (width as usize) * (height as usize) * 4;
    let file_size = (54 + pixel_bytes) as u32;
    let mut buf = Vec::with_capacity(54 + pixel_bytes);
    // BITMAPFILEHEADER (14 bytes)
    buf.extend_from_slice(b"BM");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes) — negative height = top-down!
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&(width as i32).to_le_bytes());
    buf.extend_from_slice(&(-(height as i32)).to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&32u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    buf.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    buf.extend_from_slice(&2835i32.to_le_bytes());
    buf.extend_from_slice(&2835i32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    // RGBA -> BGRA
    for px in rgba.chunks_exact(4) {
        buf.push(px[2]);
        buf.push(px[1]);
        buf.push(px[0]);
        buf.push(px[3]);
    }
    let mut f = std::fs::File::create(path)?;
    f.write_all(&buf)?;
    Ok(())
}

static PREVIEW_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Deserialize)]
pub struct PreviewRequest {
    pub input_path: String,
    pub time_sec: f64,
    pub model_id: String,
    pub weights_path: Option<String>,
    pub color_space: String,
    pub view_mode: String, // "raw" | "lut"
    pub highlight: f32,
    pub grain: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreviewResponse {
    pub before_path: String,
    pub after_path: String,
    pub width: u32,
    pub height: u32,
    pub sr_width: u32,
    pub sr_height: u32,
    pub elapsed_ms: f64,
    pub cache_hit: bool,
    pub vsr_used: String,
    pub seq: u64,
}

pub fn execute_native_preview(req: PreviewRequest) -> Result<PreviewResponse> {
    let shader_path = locate_shader_path()?;
    let c_in = CString::new(req.input_path.as_bytes())?;
    let c_shader = CString::new(shader_path.to_string_lossy().as_bytes())?;
    let c_weights = req
        .weights_path
        .as_ref()
        .and_then(|p| CString::new(p.as_bytes()).ok());

    let use_realesrgan = if req.model_id == "metal-fast" {
        0
    } else if req.weights_path.as_ref().is_some_and(|p| Path::new(p).exists()) {
        1
    } else {
        0
    };

    let c_params = CinePreviewParams {
        input_path: c_in.as_ptr(),
        weights_path: c_weights
            .as_ref()
            .map_or(std::ptr::null(), |s| s.as_ptr()),
        shader_path: c_shader.as_ptr(),
        time_sec: req.time_sec.max(0.0),
        preview_max_width: 1440,
        color_space: color_space_to_id(&req.color_space),
        view_mode: if req.view_mode == "raw" { 0 } else { 1 },
        itm_strength: (req.highlight / 100.0).clamp(0.0, 1.0),
        grain: (req.grain / 100.0).clamp(0.0, 1.0),
        use_realesrgan,
    };

    let mut raw = CinePreviewResult {
        width: 0,
        height: 0,
        sr_width: 0,
        sr_height: 0,
        elapsed_ms: 0.0,
        cache_hit: 0,
        vsr_used: [0; 64],
        error_msg: [0; 512],
        rgba_before: std::ptr::null_mut(),
        rgba_after: std::ptr::null_mut(),
        rgba_bytes: 0,
    };

    let rc = unsafe { cine_native_render_preview(&c_params, &mut raw) };
    if rc != 0 {
        let msg = cstr_buf(&raw.error_msg);
        unsafe { cine_native_free_preview(&mut raw) };
        bail!("{msg}");
    }

    let seq = PREVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
    let slot = seq % 2; // rotate 2 temp files so disk never grows
    let dir = std::env::temp_dir().join("cine_upscale_preview");
    std::fs::create_dir_all(&dir)?;
    let before_p = dir.join(format!("before_{slot}.bmp"));
    let after_p = dir.join(format!("after_{slot}.bmp"));

    let write_res = unsafe {
        let b_slice = std::slice::from_raw_parts(raw.rgba_before, raw.rgba_bytes);
        let a_slice = std::slice::from_raw_parts(raw.rgba_after, raw.rgba_bytes);
        write_topdown_bmp(&before_p, raw.width, raw.height, b_slice)
            .and_then(|_| write_topdown_bmp(&after_p, raw.width, raw.height, a_slice))
    };

    let resp = PreviewResponse {
        before_path: before_p.to_string_lossy().into_owned(),
        after_path: after_p.to_string_lossy().into_owned(),
        width: raw.width,
        height: raw.height,
        sr_width: raw.sr_width,
        sr_height: raw.sr_height,
        elapsed_ms: raw.elapsed_ms,
        cache_hit: raw.cache_hit != 0,
        vsr_used: cstr_buf(&raw.vsr_used),
        seq,
    };
    unsafe { cine_native_free_preview(&mut raw) };
    write_res?;
    Ok(resp)
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExportRequest {
    pub input_path: String,
    pub output_path: String,
    pub resolution: String,
    pub target_fps: f64,
    pub model_id: String,
    pub weights_path: Option<String>,
    pub color_space: String,
    pub highlight: f32,
    pub grain: f32,
    pub format: String,
    pub quality: u32,
    pub batch_size: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportProgressEvent {
    pub frames_out: u32,
    pub expected_frames: u32,
    pub percent: f64,
    pub proc_fps: f64,
    pub mlx_mem_mb: f64,
    pub eta_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportCompleteEvent {
    pub ok: bool,
    pub cancelled: bool,
    pub output_path: String,
    pub file_name: String,
    pub file_size_bytes: u64,
    pub elapsed_sec: f64,
    pub avg_fps: f64,
    pub vsr_used: String,
    pub vfi_used: String,
    pub error: Option<String>,
}

struct ProgressCtx {
    app: AppHandle,
}

extern "C" fn native_progress_trampoline(
    frames_out: u32,
    expected_frames: u32,
    proc_fps: f64,
    mlx_mem_mb: f64,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    let ctx = unsafe { &*(user_data as *const ProgressCtx) };
    let total = expected_frames.max(1);
    let pct = ((frames_out as f64 / total as f64) * 100.0).clamp(0.0, 99.5);
    let rem_frames = total.saturating_sub(frames_out) as f64;
    let eta = if proc_fps > 0.05 { rem_frames / proc_fps } else { 0.0 };
    let _ = ctx.app.emit(
        "export-progress",
        ExportProgressEvent {
            frames_out,
            expected_frames: total,
            percent: pct,
            proc_fps,
            mlx_mem_mb,
            eta_sec: eta,
        },
    );
}

pub fn execute_native_export(app: AppHandle, req: ExportRequest) -> ExportCompleteEvent {
    let make_err = |msg: String| ExportCompleteEvent {
        ok: false,
        cancelled: false,
        output_path: req.output_path.clone(),
        file_name: Path::new(&req.output_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        file_size_bytes: 0,
        elapsed_sec: 0.0,
        avg_fps: 0.0,
        vsr_used: String::new(),
        vfi_used: String::new(),
        error: Some(msg),
    };

    let meta = match probe_media_file(Path::new(&req.input_path)) {
        Ok(m) => m,
        Err(e) => return make_err(e.to_string()),
    };
    let (target_w, target_h) = resolve_resolution(meta.width, meta.height, &req.resolution);
    let shader_path = match locate_shader_path() {
        Ok(p) => p,
        Err(e) => return make_err(e.to_string()),
    };

    if let Some(parent) = Path::new(&req.output_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    let color_id = color_space_to_id(&req.color_space);
    let codec_id = match req.format.as_str() {
        "hevc" | "hevc-10bit" | "hevc-422" => 0,
        "prores-lt" => 1,
        "prores" | "prores-hq" => 2,
        _ => 0,
    };

    let use_realesrgan = if req.model_id == "metal-fast" {
        0
    } else if req.weights_path.as_ref().is_some_and(|p| Path::new(p).exists()) {
        1
    } else {
        0
    };

    let c_in = match CString::new(req.input_path.as_bytes()) {
        Ok(s) => s,
        Err(e) => return make_err(e.to_string()),
    };
    let c_out = match CString::new(req.output_path.as_bytes()) {
        Ok(s) => s,
        Err(e) => return make_err(e.to_string()),
    };
    let c_shader = match CString::new(shader_path.to_string_lossy().as_bytes()) {
        Ok(s) => s,
        Err(e) => return make_err(e.to_string()),
    };
    let c_weights = req
        .weights_path
        .as_ref()
        .and_then(|p| CString::new(p.as_bytes()).ok());

    let c_params = CineEnhanceParams {
        input_path: c_in.as_ptr(),
        output_path: c_out.as_ptr(),
        weights_path: c_weights
            .as_ref()
            .map_or(std::ptr::null(), |s| s.as_ptr()),
        shader_path: c_shader.as_ptr(),
        target_width: target_w,
        target_height: target_h,
        target_fps: req.target_fps,
        color_space: color_id,
        itm_strength: (req.highlight / 100.0).clamp(0.0, 1.0),
        grain: (req.grain / 100.0).clamp(0.0, 1.0),
        codec: codec_id,
        quality: req.quality.clamp(10, 100),
        use_realesrgan,
        batch_size: req.batch_size.unwrap_or(4).clamp(1, 8),
        tile_size: 960,
    };

    let mut res = CineEnhanceResult {
        frames_in: 0,
        frames_out: 0,
        elapsed_sec: 0.0,
        avg_fps: 0.0,
        peak_mlx_mem_mb: 0.0,
        cancelled: 0,
        vsr_used: [0; 64],
        vfi_used: [0; 64],
        error_msg: [0; 512],
    };

    let ctx = ProgressCtx { app };
    let rc = unsafe {
        cine_native_enhance(
            &c_params,
            Some(native_progress_trampoline),
            (&ctx as *const ProgressCtx) as *mut c_void,
            &mut res,
        )
    };

    if res.cancelled != 0 {
        return ExportCompleteEvent {
            ok: false,
            cancelled: true,
            output_path: req.output_path.clone(),
            file_name: Path::new(&req.output_path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            file_size_bytes: 0,
            elapsed_sec: res.elapsed_sec,
            avg_fps: res.avg_fps,
            vsr_used: cstr_buf(&res.vsr_used),
            vfi_used: cstr_buf(&res.vfi_used),
            error: None,
        };
    }

    if rc != 0 {
        return make_err(format!(
            "导出未能完成：{}。请检查磁盘剩余空间后重试",
            cstr_buf(&res.error_msg)
        ));
    }

    let size = std::fs::metadata(&req.output_path)
        .map(|m| m.len())
        .unwrap_or(0);

    ExportCompleteEvent {
        ok: true,
        cancelled: false,
        output_path: req.output_path.clone(),
        file_name: Path::new(&req.output_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        file_size_bytes: size,
        elapsed_sec: res.elapsed_sec,
        avg_fps: res.avg_fps,
        vsr_used: cstr_buf(&res.vsr_used),
        vfi_used: cstr_buf(&res.vfi_used),
        error: None,
    }
}
