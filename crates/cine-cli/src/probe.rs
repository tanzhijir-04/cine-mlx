use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    pub codec_name: String,
    pub pix_fmt: String,
    pub color_space: String,
    pub color_transfer: String,
    pub color_primaries: String,
    pub has_audio: bool,
    pub file_size_bytes: u64,
    pub bit_rate_kbps: f64,
}

#[derive(Deserialize)]
struct FfprobeOutput {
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
    color_space: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
    size: Option<String>,
    bit_rate: Option<String>,
}

fn parse_fraction(s: &str) -> Option<f64> {
    let mut parts = s.split('/');
    let num: f64 = parts.next()?.parse().ok()?;
    let den: f64 = parts.next().unwrap_or("1").parse().ok()?;
    if den > 0.0 && num > 0.0 {
        Some(num / den)
    } else {
        None
    }
}

pub fn probe_video(path: &Path) -> Result<VideoMetadata> {
    if !path.exists() {
        bail!("Input file does not exist: {}", path.display());
    }

    let output = Command::new("ffprobe")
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
        .context("Failed to execute ffprobe (is ffmpeg installed?)")?;

    if !output.status.success() {
        bail!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&output.stdout).context("Failed to parse ffprobe JSON")?;

    let video = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("video"))
        .context("No video stream found in file")?;

    let has_audio = parsed
        .streams
        .iter()
        .any(|s| s.codec_type.as_deref() == Some("audio"));

    let fps = video
        .avg_frame_rate
        .as_deref()
        .and_then(parse_fraction)
        .or_else(|| video.r_frame_rate.as_deref().and_then(parse_fraction))
        .unwrap_or(30.0);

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

    let bit_rate_kbps = parsed
        .format
        .bit_rate
        .as_deref()
        .and_then(|s| s.parse::<f64>().ok())
        .map(|b| b / 1000.0)
        .unwrap_or_else(|| {
            if duration > 0.0 {
                (file_size_bytes as f64 * 8.0) / (duration * 1000.0)
            } else {
                0.0
            }
        });

    Ok(VideoMetadata {
        width: video.width.unwrap_or(0),
        height: video.height.unwrap_or(0),
        fps,
        duration,
        codec_name: video
            .codec_name
            .clone()
            .unwrap_or_else(|| "unknown".to_string()),
        pix_fmt: video
            .pix_fmt
            .clone()
            .unwrap_or_else(|| "unknown".to_string()),
        color_space: video
            .color_space
            .clone()
            .unwrap_or_else(|| "bt709".to_string()),
        color_transfer: video
            .color_transfer
            .clone()
            .unwrap_or_else(|| "bt709".to_string()),
        color_primaries: video
            .color_primaries
            .clone()
            .unwrap_or_else(|| "bt709".to_string()),
        has_audio,
        file_size_bytes,
        bit_rate_kbps,
    })
}
