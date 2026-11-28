use crate::ipc::MlxWorkerClient;
use crate::probe::{VideoMetadata, probe_video};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnhanceOptions {
    pub input: PathBuf,
    pub output: PathBuf,
    pub scale: String,
    pub fps_mult: u32,
    pub color_space: String,
    pub itm_strength: f32,
    pub grain: f32,
    pub codec: String,
    pub quality: u32,
    pub vsr_backend: String,
    pub vfi_backend: String,
    pub chunk_seconds: f64,
    pub tile_size: u32,
    pub keep_cache: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct JobState {
    completed_chunks: HashSet<usize>,
}

#[derive(Debug)]
struct ChunkSpec {
    index: usize,
    start_sec: f64,
    duration_sec: f64,
    output_path: PathBuf,
}

fn round_even(v: u32) -> u32 {
    let v = v.max(2);
    if v % 2 == 0 { v } else { v + 1 }
}

fn snap_standard_width(w: u32, h: u32) -> u32 {
    let w = round_even(w);
    match h {
        1080 if (1916..=1924).contains(&w) => 1920,
        1440 if (2556..=2564).contains(&w) => 2560,
        2160 if (3836..=3844).contains(&w) => 3840,
        _ => w,
    }
}

pub fn resolve_target_resolution(src_w: u32, src_h: u32, scale_arg: &str) -> Result<(u32, u32)> {
    let aspect = src_w as f64 / src_h.max(1) as f64;
    let s = scale_arg.trim().to_lowercase();
    let (tw, th) = match s.as_str() {
        "1" | "1x" => (src_w, src_h),
        "2" | "2x" => (src_w * 2, src_h * 2),
        "3" | "3x" => (src_w * 3, src_h * 3),
        "4" | "4x" => (src_w * 4, src_h * 4),
        "1080p" | "fhd" => (((1080.0 * aspect).round() as u32), 1080),
        "2k" | "1440p" => (((1440.0 * aspect).round() as u32), 1440),
        "4k" | "2160p" | "uhd" => (((2160.0 * aspect).round() as u32), 2160),
        "6k" => {
            if aspect >= 1.0 {
                (6144, (6144.0 / aspect).round() as u32)
            } else {
                ((6144.0 * aspect).round() as u32, 6144)
            }
        }
        other => {
            if let Ok(mult) = other.trim_end_matches('x').parse::<f64>() {
                if mult <= 0.0 || mult > 16.0 {
                    bail!("Scale multiplier out of range: {scale_arg}");
                }
                (
                    (src_w as f64 * mult).round() as u32,
                    (src_h as f64 * mult).round() as u32,
                )
            } else {
                bail!(
                    "Unsupported --scale value '{scale_arg}'. Use 1x/2x/4x or 1080p/2k/4k/6k"
                );
            }
        }
    };
    let th = round_even(th);
    Ok((snap_standard_width(tw, th), th))
}

fn compute_job_hash(opts: &EnhanceOptions, meta: &VideoMetadata) -> String {
    let mut hasher = Sha256::new();
    hasher.update(opts.input.to_string_lossy().as_bytes());
    hasher.update(meta.file_size_bytes.to_le_bytes());
    hasher.update(opts.scale.as_bytes());
    hasher.update(opts.fps_mult.to_le_bytes());
    hasher.update(opts.color_space.as_bytes());
    hasher.update(format!("{:.3}", opts.itm_strength).as_bytes());
    hasher.update(format!("{:.3}", opts.grain).as_bytes());
    hasher.update(opts.codec.as_bytes());
    hasher.update(opts.quality.to_le_bytes());
    hasher.update(opts.vsr_backend.as_bytes());
    hasher.update(opts.vfi_backend.as_bytes());
    let digest = hasher.finalize();
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

pub fn run_enhance(engine_dir: &Path, opts: &EnhanceOptions) -> Result<()> {
    let t0 = Instant::now();
    let meta = probe_video(&opts.input)?;
    let (target_w, target_h) = resolve_target_resolution(meta.width, meta.height, &opts.scale)?;
    let target_fps = meta.fps * opts.fps_mult as f64;

    println!("=== Cine-Upscale (Rust Orchestrator + Python/MLX Engine) ===");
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
        "Models: VFI={} | VSR={} | ITM={:.2} | Grain={:.2} | Tile={}",
        opts.vfi_backend, opts.vsr_backend, opts.itm_strength, opts.grain, opts.tile_size
    );

    let job_hash = compute_job_hash(opts, &meta);
    let cache_dir = opts
        .output
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".cine_cache")
        .join(&job_hash);
    std::fs::create_dir_all(&cache_dir)?;

    let state_path = cache_dir.join("state.json");
    let mut state: JobState = if state_path.exists() {
        serde_json::from_str(&std::fs::read_to_string(&state_path)?).unwrap_or(JobState {
            completed_chunks: HashSet::new(),
        })
    } else {
        JobState {
            completed_chunks: HashSet::new(),
        }
    };

    let chunk_sec = opts.chunk_seconds.max(1.0);
    let total_dur = meta.duration.max(0.1);
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let mut cursor = 0.0;
    while cursor < total_dur - 1e-3 {
        let dur = (total_dur - cursor).min(chunk_sec);
        let chunk_out = cache_dir.join(format!("chunk_{idx:04}.mov"));
        chunks.push(ChunkSpec {
            index: idx,
            start_sec: cursor,
            duration_sec: dur,
            output_path: chunk_out,
        });
        cursor += dur;
        idx += 1;
    }

    println!(
        "Plan  : {} chunk(s) ({}s max/chunk), cache: {}",
        chunks.len(),
        chunk_sec,
        cache_dir.display()
    );

    let mut worker = MlxWorkerClient::spawn(engine_dir)?;
    let ping = worker.call("ping", json!({}), |_, _| {})?;
    println!(
        "Engine: MLX {} on {} (active mem: {:.1} MB)",
        ping["mlx_version"].as_str().unwrap_or("?"),
        ping["device"].as_str().unwrap_or("gpu"),
        ping["active_memory_mb"].as_f64().unwrap_or(0.0)
    );

    for chunk in &chunks {
        if state.completed_chunks.contains(&chunk.index) && chunk.output_path.exists() {
            println!(
                "  [Chunk {}/{}] Resuming: already completed, skipping.",
                chunk.index + 1,
                chunks.len()
            );
            continue;
        }

        let params = json!({
            "input_path": opts.input.canonicalize()?.to_string_lossy(),
            "output_path": chunk.output_path.to_string_lossy(),
            "start_sec": chunk.start_sec,
            "duration_sec": chunk.duration_sec,
            "src_width": meta.width,
            "src_height": meta.height,
            "src_fps": meta.fps,
            "target_width": target_w,
            "target_height": target_h,
            "fps_mult": opts.fps_mult,
            "color_space": opts.color_space,
            "itm_strength": opts.itm_strength,
            "grain": opts.grain,
            "codec": opts.codec,
            "quality": opts.quality,
            "vsr_backend": opts.vsr_backend,
            "vfi_backend": opts.vfi_backend,
            "tile_size": opts.tile_size,
        });

        let chunk_num = chunk.index + 1;
        let total_chunks = chunks.len();
        let res = worker.call("process_chunk", params, |method, payload| {
            if method == "progress" {
                let done = payload["frames_out"].as_u64().unwrap_or(0);
                let total = payload["expected_frames"].as_u64().unwrap_or(0);
                let fps = payload["proc_fps"].as_f64().unwrap_or(0.0);
                let mem = payload["mlx_mem_mb"].as_f64().unwrap_or(0.0);
                print!(
                    "\r  [Chunk {chunk_num}/{total_chunks}] frames: {done}/{total} | {fps:.2} fps | MLX GPU: {mem:.0} MB   "
                );
                let _ = std::io::stdout().flush();
            }
        })?;
        println!(
            "\r  [Chunk {chunk_num}/{total_chunks}] done: {} frames in {:.2}s (VFI={}, VSR={})                    ",
            res["frames_written"].as_u64().unwrap_or(0),
            res["elapsed_sec"].as_f64().unwrap_or(0.0),
            res["vfi_used"].as_str().unwrap_or("?"),
            res["vsr_used"].as_str().unwrap_or("?"),
        );

        state.completed_chunks.insert(chunk.index);
        std::fs::write(&state_path, serde_json::to_string_pretty(&state)?)?;
    }

    worker.shutdown();

    // Lossless concat + mux original audio
    mux_final_output(&chunks, &opts.input, &opts.output, meta.has_audio, &cache_dir)?;

    let out_meta = probe_video(&opts.output)?;
    let elapsed = t0.elapsed().as_secs_f64();
    println!("\n=== Completed in {:.2}s ===", elapsed);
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
        "Size  : {:.2} MB ({:.1} kbps)  [Input was {:.2} MB]",
        out_meta.file_size_bytes as f64 / (1024.0 * 1024.0),
        out_meta.bit_rate_kbps,
        meta.file_size_bytes as f64 / (1024.0 * 1024.0)
    );

    if !opts.keep_cache {
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    Ok(())
}

fn mux_final_output(
    chunks: &[ChunkSpec],
    orig_input: &Path,
    final_output: &Path,
    has_audio: bool,
    cache_dir: &Path,
) -> Result<()> {
    if let Some(parent) = final_output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let concat_list = cache_dir.join("concat.txt");
    let mut list_content = String::new();
    for c in chunks {
        let abs = c.output_path.canonicalize()?;
        let escaped = abs.to_string_lossy().replace('\'', "'\\''");
        list_content.push_str(&format!("file '{escaped}'\n"));
    }
    std::fs::write(&concat_list, list_content)?;

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i"])
        .arg(&concat_list);

    if has_audio {
        cmd.arg("-i")
            .arg(orig_input)
            .args(["-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy"]);
    } else {
        cmd.args(["-map", "0:v:0", "-c:v", "copy"]);
    }

    cmd.args(["-movflags", "+faststart"]).arg(final_output);

    let out = cmd.output().context("Failed to execute ffmpeg concat/mux")?;
    if !out.status.success() {
        bail!(
            "FFmpeg final mux failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(())
}
