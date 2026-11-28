use crate::pipeline::{EnhanceOptions, resolve_target_resolution};
use crate::probe::probe_video;
use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};

#[repr(C)]
pub struct CineNativeInfo {
    pub mlx_version: [c_char; 64],
    pub gpu_name: [c_char; 128],
    pub unified_memory_gb: f64,
    pub metal_ok: i32,
    pub realesrgan_available: i32,
}

#[repr(C)]
struct CineEnhanceParams {
    input_path: *const c_char,
    output_path: *const c_char,
    weights_path: *const c_char,
    itm_weights_path: *const c_char,
    shader_path: *const c_char,
    target_width: u32,
    target_height: u32,
    target_fps: f64,
    enable_vsr: i32,
    enable_vfi: i32,
    enable_color: i32,
    color_space: i32,
    itm_mode: i32,
    itm_peak_mult: f32,
    itm_strength: f32,
    grain: f32,
    container: i32,
    codec: i32,
    chroma_422: i32,
    quality: u32,
    bitrate_kbps: u32,
    keyframe_interval: u32,
    audio_mode: i32,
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
    itm_used: [c_char; 64],
    error_msg: [c_char; 512],
}

type CineProgressCb = extern "C" fn(u32, u32, f64, f64, *mut c_void);

unsafe extern "C" {
    fn cine_native_get_info(weights_path: *const c_char, out_info: *mut CineNativeInfo) -> i32;
    fn cine_native_enhance(
        params: *const CineEnhanceParams,
        cb: Option<CineProgressCb>,
        user_data: *mut c_void,
        out_result: *mut CineEnhanceResult,
    ) -> i32;
}

fn cstr_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub fn default_realesrgan_weights() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".cache/cine-upscale/models/realesrgan/model.safetensors");
    if p.exists() { Some(p) } else { None }
}

pub fn locate_shader_path() -> Result<PathBuf> {
    let cwd = std::env::current_dir()?;
    let candidates = [
        cwd.join("native/shaders/cine_kernels.metal"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/shaders/cine_kernels.metal"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c.canonicalize()?);
        }
    }
    bail!("Could not locate native/shaders/cine_kernels.metal")
}

pub fn print_native_doctor() -> Result<()> {
    let weights = default_realesrgan_weights();
    let c_weights = weights
        .as_ref()
        .and_then(|p| CString::new(p.to_string_lossy().as_bytes()).ok());
    let mut info = CineNativeInfo {
        mlx_version: [0; 64],
        gpu_name: [0; 128],
        unified_memory_gb: 0.0,
        metal_ok: 0,
        realesrgan_available: 0,
    };
    let rc = unsafe {
        cine_native_get_info(
            c_weights
                .as_ref()
                .map_or(std::ptr::null(), |s| s.as_ptr()),
            &mut info,
        )
    };
    if rc != 0 {
        bail!("cine_native_get_info failed");
    }
    println!(
        "Native : MLX C++ {} | GPU: {} ({:.1} GB working set) | Metal: {} | Zero-Copy VideoToolbox: ON",
        cstr_buf(&info.mlx_version),
        cstr_buf(&info.gpu_name),
        info.unified_memory_gb,
        if info.metal_ok != 0 { "OK" } else { "NO" }
    );
    println!(
        "Weights: Real-ESRGAN-x4 = {}",
        if info.realesrgan_available != 0 {
            format!(
                "READY ({})",
                weights.map(|p| p.display().to_string()).unwrap_or_default()
            )
        } else {
            "not downloaded (run `cine-upscale download-models --which realesrgan`)".to_string()
        }
    );
    Ok(())
}

extern "C" fn on_progress(
    frames_out: u32,
    expected_frames: u32,
    proc_fps: f64,
    mlx_mem_mb: f64,
    _user_data: *mut c_void,
) {
    print!(
        "\r  [Zero-Copy GPU] frames: {frames_out}/{expected_frames} | {proc_fps:.2} fps | MLX GPU: {mlx_mem_mb:.0} MB   "
    );
    let _ = std::io::stdout().flush();
}

pub fn run_native_enhance(opts: &EnhanceOptions, batch_size: u32) -> Result<()> {
    let meta = probe_video(&opts.input)?;
    let (target_w, target_h) = resolve_target_resolution(meta.width, meta.height, &opts.scale)?;
    let target_fps = meta.fps * opts.fps_mult as f64;

    let color_id = match opts.color_space.to_lowercase().as_str() {
        "hdr10" | "hdr10-pq" | "pq" => 0,
        "hlg" | "hdr-hlg" => 1,
        "apple-log" => 2,
        "davinci-wg" | "dwg" => 3,
        "rec709" => 4,
        other => bail!("Unsupported color space: {other} (use hdr10-pq, hdr-hlg, apple-log, davinci-wg, rec709)"),
    };

    let codec_id = match opts.codec.to_lowercase().as_str() {
        "hevc-10bit" => 0,
        "prores-lt" => 1,
        "prores-hq" => 2,
        other => bail!(
            "Native zero-copy engine supports --codec hevc-10bit | prores-lt | prores-hq (got '{other}'; use --engine python for libx265 hevc-422-10bit)"
        ),
    };

    let use_realesrgan = match opts.vsr_backend.to_lowercase().as_str() {
        "mlx-fast" => 0,
        "auto" | "realesrgan" => 1,
        other => bail!("Unsupported --vsr-backend: {other}"),
    };

    if let Some(parent) = opts.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let shader_path = locate_shader_path()?;
    let weights_path = default_realesrgan_weights();

    println!("=== Cine-Upscale NATIVE ZERO-COPY (VideoToolbox IOSurface + Metal + MLX C++) ===");
    println!(
        "Input : {} ({}x{} @ {:.2}fps, {}, {}, {:.2} MB)",
        opts.input.display(),
        meta.width,
        meta.height,
        meta.fps,
        meta.codec_name,
        meta.pix_fmt,
        meta.file_size_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Target: {} ({}x{} @ {:.2}fps, color={}, codec={}, q={})",
        opts.output.display(),
        target_w,
        target_h,
        target_fps,
        opts.color_space,
        opts.codec,
        opts.quality
    );
    println!(
        "Config: Zero-FFmpeg-Pipe | Batch={} | Tile={} | ITM={:.2} | Grain={:.2}",
        batch_size, opts.tile_size, opts.itm_strength, opts.grain
    );

    let abs_in = opts.input.canonicalize()?;
    let abs_out = if opts.output.is_absolute() {
        opts.output.clone()
    } else {
        std::env::current_dir()?.join(&opts.output)
    };

    let c_in = CString::new(abs_in.to_string_lossy().as_bytes())?;
    let c_out = CString::new(abs_out.to_string_lossy().as_bytes())?;
    let c_shader = CString::new(shader_path.to_string_lossy().as_bytes())?;
    let c_weights = weights_path
        .as_ref()
        .map(|p| CString::new(p.to_string_lossy().as_bytes()))
        .transpose()?;

    let gmnet_path = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".cache/cine-upscale/models/gmnet-realworld/model.safetensors"))
        .filter(|p| p.exists());
    let c_itm_weights = gmnet_path
        .as_ref()
        .map(|p| CString::new(p.to_string_lossy().as_bytes()))
        .transpose()?;

    let is_mp4 = opts
        .output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4"));

    let c_params = CineEnhanceParams {
        input_path: c_in.as_ptr(),
        output_path: c_out.as_ptr(),
        weights_path: c_weights
            .as_ref()
            .map_or(std::ptr::null(), |s| s.as_ptr()),
        itm_weights_path: c_itm_weights
            .as_ref()
            .map_or(std::ptr::null(), |s| s.as_ptr()),
        shader_path: c_shader.as_ptr(),
        target_width: target_w,
        target_height: target_h,
        target_fps,
        enable_vsr: 1,
        enable_vfi: if opts.fps_mult > 1 { 1 } else { 0 },
        enable_color: if color_id == 4 && opts.itm_strength <= 0.001 { 0 } else { 1 },
        color_space: color_id,
        itm_mode: if c_itm_weights.is_some() { 1 } else { 0 },
        itm_peak_mult: 5.0,
        itm_strength: opts.itm_strength,
        grain: opts.grain,
        container: if is_mp4 { 1 } else { 0 },
        codec: codec_id,
        chroma_422: 0,
        quality: opts.quality,
        bitrate_kbps: 0,
        keyframe_interval: 0,
        audio_mode: 0,
        use_realesrgan,
        batch_size,
        tile_size: opts.tile_size,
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
        itm_used: [0; 64],
        error_msg: [0; 512],
    };

    let rc = unsafe {
        cine_native_enhance(&c_params, Some(on_progress), std::ptr::null_mut(), &mut res)
    };
    println!();
    if rc != 0 {
        bail!("Native zero-copy engine failed: {}", cstr_buf(&res.error_msg));
    }

    let out_meta = probe_video(Path::new(&abs_out))?;
    println!(
        "\n=== Completed in {:.2}s ({:.2} fps avg | Peak MLX: {:.0} MB) ===",
        res.elapsed_sec, res.avg_fps, res.peak_mlx_mem_mb
    );
    println!(
        "Stages: VFI={} | VSR={} | ITM={}",
        cstr_buf(&res.vfi_used),
        cstr_buf(&res.vsr_used),
        cstr_buf(&res.itm_used)
    );
    println!(
        "Output: {} ({}x{} @ {:.2}fps, {}, {})",
        opts.output.display(),
        out_meta.width,
        out_meta.height,
        out_meta.fps,
        out_meta.codec_name,
        out_meta.pix_fmt
    );
    println!(
        "Color : primaries={} | transfer={} | space={}",
        out_meta.color_primaries, out_meta.color_transfer, out_meta.color_space
    );
    println!(
        "Size  : {:.2} MB ({:.1} kbps)  [Input was {:.2} MB | Audio: {}]",
        out_meta.file_size_bytes as f64 / (1024.0 * 1024.0),
        out_meta.bit_rate_kbps,
        meta.file_size_bytes as f64 / (1024.0 * 1024.0),
        if out_meta.has_audio { "passthrough OK" } else { "none" }
    );
    Ok(())
}
