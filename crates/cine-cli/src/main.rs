mod ipc;
mod native_ffi;
mod pipeline;
mod probe;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use ipc::MlxWorkerClient;
use native_ffi::{print_native_doctor, run_native_enhance};
use pipeline::{EnhanceOptions, run_enhance};
use probe::probe_video;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Parser)]
#[command(
    name = "cine-upscale",
    version,
    about = "Apple Silicon Native Zero-Copy (VideoToolbox IOSurface + Metal + MLX C++) video upscaler, frame interpolator, and Rec.709-to-Log enhancer"
)]
struct Cli {
    /// Path to the optional Python MLX engine directory (auto-detected by default)
    #[arg(long, global = true)]
    engine_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify Native Zero-Copy Engine (Metal + VideoToolbox + MLX C++) and optional Python engine
    Doctor,

    /// Inspect video metadata via ffprobe
    Probe { input: PathBuf },

    /// Download open-source MLX model weights (Real-ESRGAN & RIFE-4.25) from Hugging Face
    DownloadModels {
        /// Models to download: all, realesrgan, rife
        #[arg(long, default_value = "all")]
        which: String,
    },

    /// Enhance video: VFI (frame interpolation) + VSR (upscale) + Rec.709-to-Log (compact 10-bit)
    Enhance {
        /// Input video path
        input: PathBuf,

        /// Output video path (.mov recommended for 10-bit Log + NCLC tags)
        #[arg(short, long)]
        output: PathBuf,

        /// Execution engine: native (default, zero-copy VideoToolbox+Metal+MLX C++) or python (FFmpeg pipe fallback)
        #[arg(long, default_value = "native")]
        engine: String,

        /// Target scale or resolution: 1x, 2x, 4x, 1080p, 2k, 4k, 6k
        #[arg(long, default_value = "2x")]
        scale: String,

        /// Frame rate multiplier: 1 (off), 2 (e.g. 24->48 / 30->60), 4
        #[arg(long, default_value_t = 2)]
        fps_mult: u32,

        /// Output color space: apple-log, davinci-wg, acescct, rec709
        #[arg(long, default_value = "apple-log")]
        color_space: String,

        /// Inverse tone mapping (SDR->HDR headroom) strength: 0.0 to 1.0
        #[arg(long, default_value_t = 0.75)]
        itm_strength: f32,

        /// Subtle film grain in Log space to mask banding / AI artifacts: 0.0 to 1.0
        #[arg(long, default_value_t = 0.08)]
        grain: f32,

        /// Output codec preset: hevc-10bit (compact default), prores-lt, prores-hq (or hevc-422-10bit with --engine python)
        #[arg(long, default_value = "hevc-10bit")]
        codec: String,

        /// Encoding quality (1-100; higher = better quality & larger size, 68 = sweet spot for compact 10-bit Log)
        #[arg(long, default_value_t = 68)]
        quality: u32,

        /// Super-resolution backend: auto, realesrgan, mlx-fast
        #[arg(long, default_value = "auto")]
        vsr_backend: String,

        /// Frame interpolation backend: auto, rife, mlx-flow
        #[arg(long, default_value = "auto")]
        vfi_backend: String,

        /// Micro-batch size for native MLX GPU inference (1-8; default 4 maximizes Apple Silicon GPU utilization)
        #[arg(long, default_value_t = 4)]
        batch_size: u32,

        /// Chunk length in seconds for resumable processing (python engine)
        #[arg(long, default_value_t = 10.0)]
        chunk_seconds: f64,

        /// Spatial tile size for super-resolution to avoid OOM on 4K/6K
        #[arg(long, default_value_t = 960)]
        tile_size: u32,

        /// Keep intermediate chunk cache after successful completion (python engine)
        #[arg(long, default_value_t = false)]
        keep_cache: bool,
    },
}

fn locate_engine_dir(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.join("pyproject.toml").exists() {
            return Ok(p);
        }
        bail!(
            "Engine directory does not contain pyproject.toml: {}",
            p.display()
        );
    }

    let cwd = std::env::current_dir()?;
    let candidates = [
        cwd.join("engine"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine"),
    ];
    for c in candidates {
        if c.join("pyproject.toml").exists() {
            return Ok(c.canonicalize()?);
        }
    }
    bail!("Could not locate engine/ directory; pass --engine-dir <path>")
}

fn check_tool(name: &str, args: &[&str]) -> String {
    match Command::new(name).args(args).output() {
        Ok(out) if out.status.success() => {
            let txt = String::from_utf8_lossy(&out.stdout);
            txt.lines().next().unwrap_or("ok").trim().to_string()
        }
        _ => "MISSING".to_string(),
    }
}

fn run_doctor(engine_dir: Option<&Path>) -> Result<()> {
    println!("=== Cine-Upscale System Doctor ===");
    print_native_doctor()?;
    println!("ffprobe: {}", check_tool("ffprobe", &["-version"]));
    if let Some(dir) = engine_dir {
        println!("Python : optional fallback engine at {}", dir.display());
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Doctor => {
            let ed = locate_engine_dir(cli.engine_dir).ok();
            run_doctor(ed.as_deref())
        }
        Commands::Probe { input } => {
            let m = probe_video(&input)?;
            println!("{}", serde_json::to_string_pretty(&m)?);
            Ok(())
        }
        Commands::DownloadModels { which } => {
            let engine_dir = locate_engine_dir(cli.engine_dir)?;
            let mut worker = MlxWorkerClient::spawn(&engine_dir)?;
            let res = worker
                .call("download_models", json!({ "which": which }), |method, p| {
                    if method == "log" {
                        if let Some(msg) = p["message"].as_str() {
                            println!("  {msg}");
                        }
                    }
                })
                .context("Model download failed")?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            worker.shutdown();
            Ok(())
        }
        Commands::Enhance {
            input,
            output,
            engine,
            scale,
            fps_mult,
            color_space,
            itm_strength,
            grain,
            codec,
            quality,
            vsr_backend,
            vfi_backend,
            batch_size,
            chunk_seconds,
            tile_size,
            keep_cache,
        } => {
            let opts = EnhanceOptions {
                input,
                output,
                scale,
                fps_mult,
                color_space,
                itm_strength: itm_strength.clamp(0.0, 1.0),
                grain: grain.clamp(0.0, 1.0),
                codec,
                quality: quality.clamp(1, 100),
                vsr_backend,
                vfi_backend,
                chunk_seconds,
                tile_size,
                keep_cache,
            };
            match engine.to_lowercase().as_str() {
                "native" => run_native_enhance(&opts, batch_size.clamp(1, 8)),
                "python" => {
                    let engine_dir = locate_engine_dir(cli.engine_dir)?;
                    run_enhance(&engine_dir, &opts)
                }
                other => bail!("Unsupported --engine '{other}'. Use 'native' or 'python'"),
            }
        }
    }
}
