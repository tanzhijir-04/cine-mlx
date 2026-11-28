use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const REPO_API_LATEST: &str = "https://api.github.com/repos/tanzhijir-04/cine-mlx/releases/latest";

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCheckResult {
    pub has_update: bool,
    pub current_version: String,
    pub latest_version: String,
    pub release_name: String,
    pub release_notes: String,
    pub release_url: String,
    pub dmg_url: Option<String>,
    pub dmg_size_bytes: u64,
    pub can_in_place_update: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateProgressEvent {
    pub stage: String, // "downloading" | "mounting" | "installing" | "relaunching" | "cancelled" | "error"
    pub percent: f64,
    pub downloaded_mb: f64,
    pub total_mb: f64,
    pub speed_mbps: f64,
    pub message: String,
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    name: Option<String>,
    body: Option<String>,
    html_url: String,
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    size: u64,
    browser_download_url: String,
}

fn parse_semver(raw: &str) -> (u64, u64, u64) {
    let clean = raw.trim().trim_start_matches(['v', 'V']);
    let core = clean.split('-').next().unwrap_or(clean);
    let mut parts = core.split('.').map(|s| s.parse::<u64>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

pub fn detect_current_app_bundle() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    for anc in exe.ancestors() {
        if anc.extension().and_then(|e| e.to_str()) == Some("app") {
            return Some(anc.to_path_buf());
        }
    }
    None
}

pub async fn check_for_updates() -> Result<UpdateCheckResult> {
    let client = Client::builder()
        .user_agent(format!("Cine-Upscale/{CURRENT_VERSION} (macOS arm64)"))
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(8))
        .build()
        .context("初始化更新检查网络客户端失败")?;

    let resp = client
        .get(REPO_API_LATEST)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .context("暂时连不上 GitHub 更新服务器")?;

    if resp.status().as_u16() == 404 {
        // Private repo or no public release yet -> treat cleanly as up-to-date
        return Ok(UpdateCheckResult {
            has_update: false,
            current_version: CURRENT_VERSION.to_string(),
            latest_version: CURRENT_VERSION.to_string(),
            release_name: format!("v{CURRENT_VERSION}"),
            release_notes: String::new(),
            release_url: "https://github.com/tanzhijir-04/cine-mlx/releases".to_string(),
            dmg_url: None,
            dmg_size_bytes: 0,
            can_in_place_update: detect_current_app_bundle().is_some(),
        });
    }

    if !resp.status().is_success() {
        bail!("更新服务器返回状态 {}", resp.status());
    }

    let body_bytes = resp.bytes().await.context("读取版本信息失败")?;
    let rel: GhRelease = serde_json::from_slice(&body_bytes).context("解析版本信息失败")?;
    let latest_clean = rel.tag_name.trim().trim_start_matches(['v', 'V']).to_string();
    let has_update = parse_semver(&latest_clean) > parse_semver(CURRENT_VERSION);

    let dmg_asset = rel
        .assets
        .iter()
        .find(|a| a.name.to_lowercase().ends_with(".dmg"));

    Ok(UpdateCheckResult {
        has_update,
        current_version: CURRENT_VERSION.to_string(),
        latest_version: latest_clean,
        release_name: rel.name.unwrap_or_else(|| rel.tag_name.clone()),
        release_notes: rel.body.unwrap_or_default(),
        release_url: rel.html_url,
        dmg_url: dmg_asset.map(|a| a.browser_download_url.clone()),
        dmg_size_bytes: dmg_asset.map(|a| a.size).unwrap_or(0),
        can_in_place_update: detect_current_app_bundle().is_some(),
    })
}

fn emit_progress(
    app: &AppHandle,
    stage: &str,
    percent: f64,
    downloaded_mb: f64,
    total_mb: f64,
    speed_mbps: f64,
    message: impl Into<String>,
) {
    let _ = app.emit(
        "update-progress",
        UpdateProgressEvent {
            stage: stage.to_string(),
            percent,
            downloaded_mb,
            total_mb,
            speed_mbps,
            message: message.into(),
        },
    );
}

fn shell_escape(p: &Path) -> String {
    let s = p.to_string_lossy();
    format!("'{}'", s.replace('\'', "'\\''"))
}

pub async fn download_and_install_update(
    app: AppHandle,
    dmg_url: String,
    version: String,
    cancel: Arc<AtomicBool>,
) -> Result<bool> {
    let client = Client::builder()
        .user_agent(format!("Cine-Upscale/{CURRENT_VERSION} (macOS arm64)"))
        .connect_timeout(Duration::from_secs(12))
        .build()
        .context("无法创建更新下载连接")?;

    emit_progress(&app, "downloading", 1.0, 0.0, 0.0, 0.0, "正在连接安装包服务器…");

    let mut resp = client
        .get(&dmg_url)
        .send()
        .await
        .context("无法下载新版安装包，请检查网络后重试")?;
    if !resp.status().is_success() {
        bail!("安装包服务器返回状态 {}", resp.status());
    }

    let total_bytes = resp.content_length().unwrap_or(0);
    let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
    let safe_ver: String = version
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-')
        .collect();
    let dmg_path = std::env::temp_dir().join(format!("Cine-Upscale-update-{safe_ver}.dmg"));
    let mut file = File::create(&dmg_path).context("无法创建临时更新文件")?;

    let mut downloaded: u64 = 0;
    let start = Instant::now();
    let mut last_emit = Instant::now();

    while let Some(chunk) = resp.chunk().await.context("下载更新包中断")? {
        if cancel.load(Ordering::Relaxed) {
            drop(file);
            let _ = std::fs::remove_file(&dmg_path);
            emit_progress(&app, "cancelled", 0.0, 0.0, total_mb, 0.0, "已取消更新");
            return Ok(false);
        }
        file.write_all(&chunk).context("写入临时安装包失败")?;
        downloaded += chunk.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(120) {
            let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
            let speed = dl_mb / start.elapsed().as_secs_f64().max(0.05);
            let pct = if total_bytes > 0 {
                (downloaded as f64 / total_bytes as f64 * 85.0).min(85.0)
            } else {
                20.0
            };
            emit_progress(
                &app,
                "downloading",
                pct,
                dl_mb,
                total_mb,
                speed,
                format!("正在下载新版安装包… {dl_mb:.1} / {total_mb:.1} MB"),
            );
            last_emit = Instant::now();
        }
    }
    drop(file);

    let Some(app_bundle) = detect_current_app_bundle() else {
        // Running from dev binary (`cargo run`): open DMG directly for manual inspection
        emit_progress(&app, "relaunching", 100.0, total_mb, total_mb, 0.0, "下载完成，正在打开 DMG 安装包…");
        let _ = Command::new("open").arg(&dmg_path).spawn();
        return Ok(false);
    };

    emit_progress(&app, "mounting", 90.0, total_mb, total_mb, 0.0, "正在校验并挂载安装包…");
    let mount_dir = std::env::temp_dir().join(format!("Cine-Upscale-mnt-{safe_ver}"));
    let _ = std::fs::remove_dir_all(&mount_dir);
    std::fs::create_dir_all(&mount_dir).context("无法创建挂载目录")?;

    let attach = Command::new("hdiutil")
        .args(["attach", "-nobrowse", "-readonly", "-quiet", "-mountpoint"])
        .arg(&mount_dir)
        .arg(&dmg_path)
        .status()
        .context("无法挂载 DMG 安装包")?;
    if !attach.success() {
        let _ = std::fs::remove_file(&dmg_path);
        bail!("挂载 DMG 失败，请稍后手动下载安装");
    }

    let src_app = mount_dir.join("Cine-Upscale.app");
    if !src_app.exists() {
        let _ = Command::new("hdiutil").args(["detach", "-quiet"]).arg(&mount_dir).status();
        let _ = std::fs::remove_file(&dmg_path);
        bail!("安装包内未找到 Cine-Upscale.app");
    }

    emit_progress(&app, "installing", 96.0, total_mb, total_mb, 0.0, "即将替换并自动重启到新版本…");

    // Spawn a detached shell helper that waits for our process to exit cleanly,
    // replaces the .app bundle atomically with ditto, cleans quarantine & DMG, and relaunches.
    let pid = std::process::id();
    let script = format!(
        "for i in $(seq 1 40); do kill -0 {pid} 2>/dev/null || break; sleep 0.1; done; \
         rm -rf {dst_old}; \
         mv {dst} {dst_old} && ditto {src} {dst} && rm -rf {dst_old} || ( [ -d {dst_old} ] && mv {dst_old} {dst} ); \
         xattr -dr com.apple.quarantine {dst} 2>/dev/null || true; \
         hdiutil detach -quiet {mnt} 2>/dev/null || true; \
         rm -rf {mnt} {dmg}; \
         open -a {dst}",
        pid = pid,
        src = shell_escape(&src_app),
        dst = shell_escape(&app_bundle),
        dst_old = shell_escape(&app_bundle.with_extension("app.old")),
        mnt = shell_escape(&mount_dir),
        dmg = shell_escape(&dmg_path),
    );

    Command::new("/bin/sh")
        .args(["-c", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("无法启动热更新安装脚本")?;

    emit_progress(&app, "relaunching", 100.0, total_mb, total_mb, 0.0, "更新已就绪，正在重启…");
    Ok(true)
}
