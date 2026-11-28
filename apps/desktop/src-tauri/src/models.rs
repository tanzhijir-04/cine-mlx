use anyhow::{Context, Result, bail};
use reqwest::Client;
use reqwest::header::RANGE;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub short_name: String,
    pub category: String,     // "vsr" | "vfi"
    pub category_label: String,
    pub badge: String,        // UX Writer short badge
    pub summary: String,      // UX Writer 1-sentence what it does
    pub detail: String,       // UX Writer when to use it
    pub size_label: String,
    pub expected_bytes: u64,
    pub builtin: bool,
    pub installed: bool,
    pub native_accel: bool,   // runs directly in zero-copy C++ MLX / Metal engine
    pub local_path: Option<String>,
    pub url: Option<String>,
    pub repo_id: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgressEvent {
    pub model_id: String,
    pub status: String, // "downloading" | "completed" | "cancelled" | "error"
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub percent: f64,
    pub speed_mbps: f64,
    pub threads: usize,
    pub chunk_percents: Vec<f64>,
    pub error: Option<String>,
}

pub struct DownloadManager {
    active_cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    client: Client,
}

impl DownloadManager {
    pub fn new() -> Self {
        let client = Client::builder()
            .user_agent("Cine-Upscale/0.2.0 (macOS Apple Silicon)")
            .connect_timeout(Duration::from_secs(15))
            .build()
            .expect("Failed to create HTTP client");
        Self {
            active_cancels: Mutex::new(HashMap::new()),
            client,
        }
    }

    pub fn cancel(&self, model_id: &str) {
        if let Ok(map) = self.active_cancels.lock() {
            if let Some(flag) = map.get(model_id) {
                flag.store(true, Ordering::SeqCst);
            }
        }
    }

    pub fn cancel_all(&self) {
        if let Ok(map) = self.active_cancels.lock() {
            for flag in map.values() {
                flag.store(true, Ordering::SeqCst);
            }
        }
    }

    pub fn active_count(&self) -> usize {
        self.active_cancels.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub async fn download_multithreaded(
        self: Arc<Self>,
        app: AppHandle,
        model_id: String,
        requested_threads: usize,
    ) -> Result<String> {
        let catalog = list_model_catalog();
        let model = catalog
            .into_iter()
            .find(|m| m.id == model_id)
            .with_context(|| format!("找不到模型：{model_id}"))?;

        if model.builtin {
            return Ok(String::new());
        }
        let url = model
            .url
            .clone()
            .with_context(|| format!("模型 {} 暂无下载地址", model.name))?;
        let dest = model_weight_path(&model.id);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let part_path = dest.with_extension("safetensors.part");

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut map = self.active_cancels.lock().unwrap();
            if map.contains_key(&model_id) {
                bail!("该模型正在下载中");
            }
            map.insert(model_id.clone(), cancel_flag.clone());
        }

        let result = self
            .run_parallel_download(
                &app,
                &model_id,
                &url,
                &part_path,
                &dest,
                requested_threads.clamp(1, 16),
                cancel_flag.clone(),
            )
            .await;

        {
            let mut map = self.active_cancels.lock().unwrap();
            map.remove(&model_id);
        }

        match result {
            Ok(final_path) => {
                let size = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressEvent {
                        model_id: model_id.clone(),
                        status: "completed".to_string(),
                        total_bytes: size,
                        downloaded_bytes: size,
                        percent: 100.0,
                        speed_mbps: 0.0,
                        threads: requested_threads.clamp(1, 16),
                        chunk_percents: vec![100.0; requested_threads.clamp(1, 16)],
                        error: None,
                    },
                );
                Ok(final_path.to_string_lossy().into_owned())
            }
            Err(e) => {
                let _ = std::fs::remove_file(&part_path);
                let is_cancelled = cancel_flag.load(Ordering::SeqCst);
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressEvent {
                        model_id: model_id.clone(),
                        status: if is_cancelled { "cancelled" } else { "error" }.to_string(),
                        total_bytes: 0,
                        downloaded_bytes: 0,
                        percent: 0.0,
                        speed_mbps: 0.0,
                        threads: 0,
                        chunk_percents: vec![],
                        error: if is_cancelled {
                            None
                        } else {
                            Some(format!("下载未能完成：{e}。请检查网络后重试"))
                        },
                    },
                );
                Err(e)
            }
        }
    }

    async fn run_parallel_download(
        &self,
        app: &AppHandle,
        model_id: &str,
        url: &str,
        part_path: &Path,
        final_path: &Path,
        threads: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<PathBuf> {
        // Probe total size & range support via a 1-byte Range request (follows HF CDN redirects!)
        let probe_resp = self
            .client
            .get(url)
            .header(RANGE, "bytes=0-0")
            .send()
            .await
            .context("无法连接模型服务器")?;

        if !probe_resp.status().is_success() && probe_resp.status().as_u16() != 206 {
            bail!("服务器返回状态 {}", probe_resp.status());
        }

        let resolved_url = probe_resp.url().to_string();
        let supports_range = probe_resp.status().as_u16() == 206;
        let total_bytes: u64 = probe_resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.rsplit('/').next())
            .and_then(|n| n.parse::<u64>().ok())
            .or_else(|| probe_resp.content_length())
            .unwrap_or(0);

        // Pre-allocate destination file so all threads can write directly at byte offsets
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part_path)
            .context("无法创建本地模型缓存文件")?;

        let effective_threads = if supports_range && total_bytes >= 512 * 1024 {
            threads
        } else {
            1
        };

        if total_bytes > 0 {
            file.set_len(total_bytes)?;
        }
        let shared_file = Arc::new(file);
        let chunk_done: Arc<Vec<AtomicU64>> = Arc::new(
            (0..effective_threads)
                .map(|_| AtomicU64::new(0))
                .collect(),
        );
        let chunk_sizes: Arc<Vec<u64>> = Arc::new(if effective_threads == 1 {
            vec![total_bytes.max(1)]
        } else {
            let base = total_bytes / effective_threads as u64;
            (0..effective_threads)
                .map(|i| {
                    let start = i as u64 * base;
                    let end = if i + 1 == effective_threads {
                        total_bytes - 1
                    } else {
                        (i as u64 + 1) * base - 1
                    };
                    end - start + 1
                })
                .collect()
        });

        let start_time = Instant::now();
        let stop_reporter = Arc::new(AtomicBool::new(false));

        // Progress reporter task (emits real-time per-thread progress & aggregate MB/s)
        let rep_app = app.clone();
        let rep_id = model_id.to_string();
        let rep_done = chunk_done.clone();
        let rep_sizes = chunk_sizes.clone();
        let rep_stop = stop_reporter.clone();
        let rep_handle = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(120));
            while !rep_stop.load(Ordering::Relaxed) {
                interval.tick().await;
                let mut sum: u64 = 0;
                let mut per_chunk = Vec::with_capacity(effective_threads);
                for i in 0..effective_threads {
                    let d = rep_done[i].load(Ordering::Relaxed);
                    sum += d;
                    let sz = rep_sizes[i].max(1);
                    per_chunk.push(((d as f64 / sz as f64) * 100.0).min(100.0));
                }
                let elapsed = start_time.elapsed().as_secs_f64().max(0.05);
                let speed_mbps = (sum as f64 / (1024.0 * 1024.0)) / elapsed;
                let pct = if total_bytes > 0 {
                    ((sum as f64 / total_bytes as f64) * 100.0).min(99.9)
                } else {
                    0.0
                };
                let _ = rep_app.emit(
                    "model-download-progress",
                    DownloadProgressEvent {
                        model_id: rep_id.clone(),
                        status: "downloading".to_string(),
                        total_bytes,
                        downloaded_bytes: sum,
                        percent: pct,
                        speed_mbps,
                        threads: effective_threads,
                        chunk_percents: per_chunk,
                        error: None,
                    },
                );
            }
        });

        // Spawn N parallel HTTP Range worker tasks
        let mut handles = Vec::with_capacity(effective_threads);
        let base_chunk = if effective_threads > 0 {
            total_bytes / effective_threads as u64
        } else {
            total_bytes
        };

        for idx in 0..effective_threads {
            let client = self.client.clone();
            let req_url = resolved_url.clone();
            let f = shared_file.clone();
            let done_vec = chunk_done.clone();
            let c_flag = cancel.clone();

            let start = idx as u64 * base_chunk;
            let end = if idx + 1 == effective_threads {
                total_bytes.saturating_sub(1)
            } else {
                (idx as u64 + 1) * base_chunk - 1
            };

            handles.push(tokio::spawn(async move {
                let mut req = client.get(&req_url);
                if effective_threads > 1 {
                    req = req.header(RANGE, format!("bytes={start}-{end}"));
                }
                let mut resp = req.send().await.context("分片连接失败")?;
                if !resp.status().is_success() && resp.status().as_u16() != 206 {
                    bail!("分片 {} 返回状态 {}", idx, resp.status());
                }

                let mut offset = start;
                while let Some(chunk) = resp.chunk().await.context("读取分片数据失败")? {
                    if c_flag.load(Ordering::Relaxed) {
                        bail!("已取消下载");
                    }
                    f.write_all_at(&chunk, offset)
                        .context("写入本地文件失败")?;
                    offset += chunk.len() as u64;
                    done_vec[idx].fetch_add(chunk.len() as u64, Ordering::Relaxed);
                }
                Ok::<(), anyhow::Error>(())
            }));
        }

        let mut first_err: Option<anyhow::Error> = None;
        for h in handles {
            match h.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    cancel.store(true, Ordering::SeqCst);
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(e) => {
                    cancel.store(true, Ordering::SeqCst);
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("下载任务异常退出: {e}"));
                    }
                }
            }
        }

        stop_reporter.store(true, Ordering::SeqCst);
        let _ = rep_handle.await;

        if let Some(err) = first_err {
            return Err(err);
        }
        if cancel.load(Ordering::SeqCst) {
            bail!("已取消下载");
        }

        drop(shared_file);
        std::fs::rename(part_path, final_path).context("保存模型文件失败")?;
        Ok(final_path.to_path_buf())
    }
}

pub fn models_root_dir() -> PathBuf {
    let home = std::env::var_os("HOME").unwrap_or_default();
    let d = PathBuf::from(home).join(".cache/cine-upscale/models");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn model_weight_path(model_id: &str) -> PathBuf {
    // 1. Check bundled weights inside Cine-Upscale.app/Contents/Resources/models/<id>/model.safetensors
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            let bundled = macos_dir
                .join("../Resources/models")
                .join(model_id)
                .join("model.safetensors");
            if bundled.exists() {
                return bundled;
            }
        }
    }
    // 2. Check development workspace native/models/<id>/model.safetensors
    let dev_bundled = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../native/models")
        .join(model_id)
        .join("model.safetensors");
    if dev_bundled.exists() {
        return dev_bundled;
    }
    // 3. Default user cache dir (~/.cache/cine-upscale/models)
    let root = models_root_dir();
    if model_id == "realesrgan-general-x4v3" {
        return root.join("realesrgan/model.safetensors");
    }
    root.join(model_id).join("model.safetensors")
}

pub fn delete_model_weights(model_id: &str) -> Result<()> {
    if model_id == "metal-fast"
        || model_id == "metal-pyramid4-vfi"
        || model_id == "gmnet-realworld"
        || model_id == "gmnet-cinema"
    {
        bail!("这是软件内置核心引擎权重，无需删除");
    }
    let p = model_weight_path(model_id);
    if p.exists() {
        std::fs::remove_file(&p).context("删除模型文件失败")?;
    }
    Ok(())
}

/// Curated Apple Silicon MLX model catalog with UX Writer Chinese copy
pub fn list_model_catalog() -> Vec<ModelInfo> {
    let specs: Vec<(&str, &str, &str, &str, &str, &str, &str, &str, &str, u64, bool, bool, Option<&str>, &str)> = vec![
        (
            "gmnet-realworld",
            "GMNet 实拍高光重建 (1015 nit)",
            "GMNet 实拍",
            "itm",
            "色彩与 HDR",
            "ICLR 2025 · 内置 BF16",
            "AI 语义识别画面中的真实光源与反光，精准拓展 +2.3 档线性动态范围而不毁肤色。",
            "专攻 Rec.709 转 Apple Log / DWG / HDR10，适合手机直出、微单实拍与室内外大光比。",
            "3.9 MB",
            3_850_000,
            true,
            true,
            None,
            "qtlark/GMNet (ICLR 2025 · Realworld BF16)",
        ),
        (
            "gmnet-cinema",
            "GMNet 电影高光重建 (800 nit)",
            "GMNet 电影",
            "itm",
            "色彩与 HDR",
            "ICLR 2025 · 内置 BF16",
            "基于 HDR 电影母版数据训练，提供最高 +3.0 档柔和胶片高光滚降。",
            "适合影视片花、逆光晚霞、霓虹夜景，导入达芬奇压高光时保留通透质感。",
            "3.9 MB",
            3_850_000,
            true,
            true,
            None,
            "qtlark/GMNet (ICLR 2025 · Synthetic Cinema BF16)",
        ),
        (
            "realesrgan-general-x4v3",
            "Real-ESRGAN 通用超分",
            "通用超分",
            "vsr",
            "画质超分",
            "默认推荐",
            "把偏糊的实拍画面变清晰，补回建筑轮廓与人像细节。",
            "适合大多数 480p 到 4K 的日常素材，速度与画质最均衡。",
            "2.3 MB",
            2_430_000,
            false,
            true,
            Some("https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3/resolve/main/model.safetensors"),
            "mlx-community/Real-ESRGAN-general-x4v3",
        ),
        (
            "realesrgan-general-wdn",
            "Real-ESRGAN 夜景降噪",
            "夜景降噪",
            "vsr",
            "画质超分",
            "暗光专用",
            "放大的同时抹平夜景噪点和压缩块，让画面更干净通透。",
            "适合手机暗光拍摄、室内高感光或老旧低码率视频。",
            "2.3 MB",
            2_430_000,
            false,
            true,
            Some("https://huggingface.co/mlx-community/Real-ESRGAN-general-x4v3/resolve/main/model_wdn.safetensors"),
            "mlx-community/Real-ESRGAN-general-x4v3",
        ),
        (
            "metal-fast",
            "原生极速锐化",
            "极速锐化",
            "vsr",
            "画质超分",
            "内置 · 90+ fps",
            "直接在苹果 GPU 上放大并增强边缘微对比，无需等待下载。",
            "适合先快速预览调色效果，或超长视频高效率批量导出。",
            "内置",
            0,
            true,
            true,
            None,
            "Apple Metal Native",
        ),
        (
            "realesrgan-x4plus",
            "Real-ESRGAN 精细修复",
            "精细修复",
            "vsr",
            "画质超分",
            "RRDB 23层 · 高画质",
            "用 23 层深度残差网络重建模糊老片的真实纹理，细节更扎实自然。",
            "支持原生 MLX GPU 推理，运算量较大，适合精修重要镜头或特写画面。",
            "32 MB",
            33_464_000,
            false,
            true,
            Some("https://huggingface.co/mlx-community/Real-ESRGAN-x4plus/resolve/main/model.safetensors"),
            "mlx-community/Real-ESRGAN-x4plus",
        ),
        (
            "realesrgan-anime-6b",
            "Real-ESRGAN 动漫线条",
            "动漫线条",
            "vsr",
            "画质超分",
            "RRDB 6层 · 动漫/录屏",
            "专门还原干脆利落的轮廓线与平涂色块，不糊边不发虚。",
            "支持原生 MLX GPU 推理，适合动画番剧、游戏录屏以及带文字的画面。",
            "17 MB",
            17_938_799,
            false,
            true,
            Some("https://huggingface.co/mlx-community/Real-ESRGAN-x4plus-anime-6B/resolve/main/model.safetensors"),
            "mlx-community/Real-ESRGAN-x4plus-anime-6B",
        ),
        (
            "metal-pyramid4-vfi",
            "原生 4 层双向光流补帧",
            "4 层光流",
            "vfi",
            "流畅补帧",
            "内置 · 50+ fps",
            "通过 4 层图像金字塔追踪高速运动，配合前后向遮挡检测与镜头切变跳过，减少拖影。",
            "纯 Apple Metal GPU 零拷贝实时计算，支持 1–240 fps 任意目标帧率，无需额外下载。",
            "内置",
            0,
            true,
            true,
            None,
            "Apple Metal Native Pyramid-4 Flow",
        ),
        (
            "rife-4.25",
            "RIFE 4.25 神经补帧",
            "RIFE 4.25",
            "vfi",
            "流畅补帧",
            "CLI / 实验权重",
            "神经网络光流补帧权重，目前供命令行 Python MLX 引擎使用；桌面零拷贝导出将自动由内置 4 层光流接管。",
            "桌面端原生 C++ 推理适配中，日常使用推荐直接选用内置「原生 4 层双向光流补帧」。",
            "22 MB",
            22_500_000,
            false,
            false,
            Some("https://huggingface.co/mlx-community/RIFE-4.25/resolve/main/model.safetensors"),
            "mlx-community/RIFE-4.25",
        ),
    ];

    specs
        .into_iter()
        .map(
            |(
                id,
                name,
                short_name,
                category,
                category_label,
                badge,
                summary,
                detail,
                size_label,
                expected_bytes,
                builtin,
                native_accel,
                url,
                repo_id,
            )| {
                let path = model_weight_path(id);
                let has_file = path.exists() && path.metadata().map(|m| m.len() > 1024).unwrap_or(false);
                let installed = builtin || has_file;
                ModelInfo {
                    id: id.to_string(),
                    name: name.to_string(),
                    short_name: short_name.to_string(),
                    category: category.to_string(),
                    category_label: category_label.to_string(),
                    badge: badge.to_string(),
                    summary: summary.to_string(),
                    detail: detail.to_string(),
                    size_label: size_label.to_string(),
                    expected_bytes,
                    builtin,
                    installed,
                    native_accel,
                    local_path: if has_file {
                        Some(path.to_string_lossy().into_owned())
                    } else {
                        None
                    },
                    url: url.map(|s| s.to_string()),
                    repo_id: repo_id.to_string(),
                }
            },
        )
        .collect()
}
